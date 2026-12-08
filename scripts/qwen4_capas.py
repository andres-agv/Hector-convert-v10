#!/usr/bin/env python3
"""Referencia e importancia del Qwen4 grande (35B-A3B) con transformers, una capa cada vez.

    qwen4_capas.py referencia <checkpoint/> <ids/> <salida/>
    qwen4_capas.py importancia <checkpoint/> <textos/> <salida/> [--tokens 8192] [--doc 1024]

Los 113 GB del checkpoint no caben en RAM. El modelo se crea sin pesos (`meta`) y cada capa
recibe los suyos justo antes de calcular y los suelta al acabar; la tabla de n-gramas (41 GB)
no se carga: se leen de sus trozos solo las filas de la secuencia. El cálculo es el de
transformers tal cual, en FP32 en la CPU. El cargador es el de Hector-engine-v1.1,
tools/qwen4/qwen4_ref_grande.py.

referencia: cada `<ids>/*.ids` (ids separados por espacios) en una pasada, sin caché. Escribe
`<salida>/<nombre>.tsv` con una línea por posición: posición, argmax, su logit, segundo, su
logit (como llama-argmax-all; la predicción de i es el token i+1).

importancia: los .txt de <textos/> en documentos de --doc tokens hasta --tokens, todos en un
lote para que cada capa se lea una vez. Para cada nn.Linear de las capas y la cabeza, la media
del cuadrado de su entrada por columna: `<salida>/<nombre del peso en el checkpoint>.f32`. Para
los expertos, lo mismo por experto y solo con los tokens que el enrutador le manda:
`…mlp.experts.gate_up_proj.f32` (entrada de la capa) y `…mlp.experts.down_proj.f32`
(silu(gate)·up), [expertos, columnas] seguidos. Un experto sin tokens va con importancia 1.
Es lo que lee `hnf10 convert --importance`. Los textos no deben salir del corpus de evaluación.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

RAIZ = 'model.language_model.'


TIPOS = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'I64': torch.int64}


class Pesos:
    """Los tensores del checkpoint por nombre, leídos con read y no mapeados: en Windows,
    safe_open mapea cada fichero contando contra el límite de memoria, y 33 ficheros de
    3,5 GB abiertos no caben con un archivo de paginación pequeño."""
    def __init__(self, carpeta):
        self.donde = {}                       # nombre -> (fichero, dtype, forma, inicio en bytes)
        for ruta in sorted(carpeta.glob('*.safetensors')):
            with open(ruta, 'rb') as f:
                largo = int.from_bytes(f.read(8), 'little')
                cabecera = json.loads(f.read(largo))
            for nombre, info in cabecera.items():
                if nombre != '__metadata__':
                    self.donde[nombre] = (ruta, info['dtype'], info['shape'], 8 + largo + info['data_offsets'][0])

    def forma(self, nombre):
        return self.donde[nombre][2]

    def leer(self, nombre, primera=0, filas=None):
        """Filas [primera, primera + filas) del tensor (todas si filas es None), en su dtype."""
        ruta, tipo, forma, inicio = self.donde[nombre]
        dt = TIPOS[tipo]
        fila = int(np.prod(forma[1:])) if len(forma) > 1 else 1
        filas = (forma[0] if forma else 1) - primera if filas is None else filas
        ancho = torch.empty((), dtype=dt).element_size()
        with open(ruta, 'rb') as f:
            f.seek(inicio + primera * fila * ancho)
            datos = bytearray(f.read(filas * fila * ancho))
        t = torch.frombuffer(datos, dtype=dt) if datos else torch.empty(0, dtype=dt)
        return t.reshape([filas] + list(forma[1:]) if forma else [])

    def tensor(self, nombre):
        t = self.leer(nombre)
        return t if t.dtype == torch.int64 else t.float()

    def con_prefijo(self, prefijo, quitar=''):
        return {n[len(prefijo):]: self.tensor(n) for n in self.donde
                if n.startswith(prefijo) and not (quitar and quitar in n)}


class TablaPerezosa(torch.nn.Module):
    """Hace de nn.Embedding de la tabla de n-gramas leyendo solo las filas que se piden."""
    def __init__(self, pesos, prefijo):
        super().__init__()
        self.pesos = pesos
        self.trozos = []
        k = 0
        while prefijo + 'shard_%d.weight' % k in pesos.donde:
            nombre = prefijo + 'shard_%d.weight' % k
            self.trozos.append((nombre, pesos.forma(nombre)[0]))
            k += 1
        self.inicio = np.cumsum([0] + [f for _, f in self.trozos])
        self.weight = torch.zeros(1)          # la referencia mira su dispositivo

    def forward(self, ids):
        planos = ids.reshape(-1).tolist()
        cache = {}
        filas = []
        for i in planos:
            if i not in cache:
                t = int(np.searchsorted(self.inicio, i, side='right')) - 1
                cache[i] = self.pesos.leer(self.trozos[t][0], i - int(self.inicio[t]), 1)[0].float()
            filas.append(cache[i])
        return torch.stack(filas).reshape(*ids.shape, -1)


def modelo_por_capas(carpeta):
    """El modelo sin pesos, con ganchos que cargan cada capa al entrar y la sueltan al salir."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding
    pesos = Pesos(carpeta)
    config = Qwen4MoeTextConfig(**json.loads((carpeta / 'config.json').read_text())['text_config'])
    with torch.device('meta'):
        modelo = Qwen4MoeForCausalLM(config).float().eval()
    lm = modelo.model
    lm.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    for modulo, prefijo in ((lm.embed_tokens, RAIZ + 'embed_tokens.'),
                            (lm.hyper_connection_mixer, RAIZ + 'hyper_connection_mixer.'),
                            (modelo.lm_head, 'lm_head.')):
        modulo.to_empty(device='cpu')
        modulo.load_state_dict(pesos.con_prefijo(prefijo), assign=True)

    def cargar(capa, _entradas, l):
        t0 = time.time()
        prefijo = RAIZ + 'layers.%d.' % l
        tabla = None
        if capa.ple is not None:
            tabla = TablaPerezosa(pesos, prefijo + 'ple.ple_embedding.ngram_embedding.')
            capa.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        # Sin to_empty: reservaría la capa en FP32 antes de cargarla y habría dos copias a la vez
        # (unos 9 GB con los expertos), más de lo que deja el límite de memoria de Windows.
        capa.load_state_dict(pesos.con_prefijo(prefijo, quitar='ngram_embedding.shard_'), strict=False, assign=True)
        if tabla is not None:
            capa.ple.ple_embedding.ngram_embedding = tabla
        vacios = [n for n, t in list(capa.named_parameters()) + list(capa.named_buffers()) if t.is_meta]
        if vacios:
            raise RuntimeError('capa %d: sin pesos en el checkpoint: %s' % (l, vacios[:5]))
        print('capa %d cargada en %.1f s' % (l, time.time() - t0), flush=True)

    def soltar(capa, _entradas, _salida):
        capa.to('meta')                       # sin devolver nada: lo que devuelva un gancho sustituye la salida

    for l, capa in enumerate(lm.layers):
        capa.register_forward_pre_hook(lambda m, e, l=l: cargar(m, e, l))
        capa.register_forward_hook(soltar)
    return modelo, pesos


def referencia(args):
    torch.set_grad_enabled(False)
    modelo, _ = modelo_por_capas(Path(args.modelo))
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for fichero in sorted(Path(args.entrada).glob('*.ids')):
        ids = [int(v) for v in fichero.read_text().split()]
        t0 = time.time()
        logits = modelo(torch.tensor([ids]), use_cache=False).logits[0].float()
        dos = torch.topk(logits, 2, dim=-1)
        with open(salida / (fichero.stem + '.tsv'), 'w') as f:
            for i in range(len(ids)):
                (a, b), (la, lb) = dos.indices[i].tolist(), dos.values[i].tolist()
                f.write('%d\t%d\t%.6f\t%d\t%.6f\n' % (i, a, la, b, lb))
        print('%s: %d posiciones en %.0f s' % (fichero.stem, len(ids), time.time() - t0), flush=True)


def importancia(args):
    from tokenizers import Tokenizer
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    modelo, pesos = modelo_por_capas(carpeta)
    tok = Tokenizer.from_file(str(carpeta / 'tokenizer-compat' / 'tokenizer.json'))
    textos = sorted(Path(args.entrada).glob('*.txt'))
    ids = [tok.encode(p.read_text(encoding='utf-8'), add_special_tokens=False).ids for p in textos]
    docs, parte = [], 0
    while len(docs) * args.doc < args.tokens:
        nuevos = [t[parte * args.doc:(parte + 1) * args.doc] for t in ids if len(t) >= (parte + 1) * args.doc]
        if not nuevos:
            break
        docs += nuevos[:args.tokens // args.doc - len(docs)]
        parte += 1
    if not docs:
        raise SystemExit('ningún texto llega a %d tokens' % args.doc)
    print('%d documentos de %d tokens de %d textos' % (len(docs), args.doc, len(textos)), flush=True)

    sumas, cuentas = {}, {}
    def acumular(nombre, x):
        x = x.reshape(-1, x.shape[-1]).double()
        sumas[nombre] = sumas.get(nombre, 0) + (x * x).sum(0)
        cuentas[nombre] = cuentas.get(nombre, 0) + x.shape[0]

    lm = modelo.model
    for nombre, modulo in list(lm.named_modules()):
        if isinstance(modulo, torch.nn.Linear) and nombre.startswith('layers.'):
            peso = RAIZ + nombre + '.weight'
            if peso in pesos.donde:
                modulo.register_forward_pre_hook(lambda m, e, peso=peso: acumular(peso, e[0]))
    modelo.lm_head.register_forward_pre_hook(lambda m, e: acumular('lm_head.weight', e[0]))

    expertos = {}
    def de_expertos(m, entradas, l):
        x, indices = entradas[0], entradas[1]
        E = m.num_experts
        gu, dn = RAIZ + 'layers.%d.mlp.experts.gate_up_proj' % l, RAIZ + 'layers.%d.mlp.experts.down_proj' % l
        if gu not in expertos:
            expertos[gu] = (torch.zeros(E, x.shape[-1], dtype=torch.float64), torch.zeros(E, dtype=torch.float64))
            expertos[dn] = (torch.zeros(E, m.intermediate_dim, dtype=torch.float64), torch.zeros(E, dtype=torch.float64))
        for e in torch.unique(indices).tolist():
            if e < 0 or e >= E:
                continue
            filas = (indices == e).any(-1).nonzero()[:, 0]
            xe = x[filas]
            gate, up = torch.nn.functional.linear(xe, m.gate_up_proj[e]).chunk(2, dim=-1)
            act = m.act_fn(gate) * up
            for clave, v in ((gu, xe), (dn, act)):
                expertos[clave][0][e] += (v.double() ** 2).sum(0)
                expertos[clave][1][e] += v.shape[0]

    for l, capa in enumerate(lm.layers):
        if hasattr(capa.mlp, 'experts'):
            capa.mlp.experts.register_forward_pre_hook(lambda m, e, l=l: de_expertos(m, e, l))

    t0 = time.time()
    modelo(torch.tensor(docs), use_cache=False, logits_to_keep=1)
    print('pasada en %.0f s' % (time.time() - t0), flush=True)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for nombre, s in sumas.items():
        (s / cuentas[nombre]).float().numpy().astype('<f4').tofile(salida / (nombre + '.f32'))
    vacios = 0
    for nombre, (s, n) in expertos.items():
        media = torch.where(n[:, None] > 0, s / n.clamp(min=1)[:, None], torch.ones_like(s))
        vacios += int((n == 0).sum())
        media.float().numpy().astype('<f4').tofile(salida / (nombre + '.f32'))
    with open(salida / 'calibracion.json', 'w') as f:
        json.dump({'textos': [p.name for p in textos], 'documentos': len(docs), 'doc': args.doc,
                   'tokens': len(docs) * args.doc, 'matrices': len(sumas), 'expertos': len(expertos) // 2,
                   'expertos_sin_tokens': vacios // 2}, f, ensure_ascii=False, indent=1)
    print('%d matrices y %d capas de expertos en %s (%d expertos sin tokens)' %
          (len(sumas), len(expertos) // 2, salida, vacios // 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modo', choices=['referencia', 'importancia'])
    ap.add_argument('modelo')
    ap.add_argument('entrada')
    ap.add_argument('salida')
    ap.add_argument('--tokens', type=int, default=8192)
    ap.add_argument('--doc', type=int, default=1024)
    args = ap.parse_args()
    (referencia if args.modo == 'referencia' else importancia)(args)


if __name__ == '__main__':
    main()
