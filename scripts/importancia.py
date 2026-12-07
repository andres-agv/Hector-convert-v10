#!/usr/bin/env python3
"""Importancia por columna de cada matriz lineal de un modelo, para `hnf10 convert --importance`.

    importancia.py <checkpoint/> <textos/> <salida/> [--tokens 8192] [--doc 1024]

Pasa los .txt de <textos/> por el modelo con transformers, en documentos de --doc tokens hasta
--tokens en total, y guarda para cada nn.Linear de las capas y la cabeza la media del cuadrado
de su entrada por columna: `<salida>/<nombre del peso en el checkpoint>.f32`, un f32 por
columna, en orden. Es lo que mide la imatrix de llama.cpp: las columnas que más pesan en la
salida son las que la cuantización tiene que respetar más.

Los pesos de las capas se guardan en bf16 (como vienen) y cada capa pasa a fp32 solo mientras
calcula, y vuelve después a los pesos del fichero mapeado: el Gemma 4 12B cabe en 22 GB de RAM. Los textos de calibración no deben salir
del corpus con que se va a evaluar el resultado.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('textos')
    ap.add_argument('salida')
    ap.add_argument('--tokens', type=int, default=8192)
    ap.add_argument('--doc', type=int, default=1024)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    # Los nombres de los pesos en el checkpoint: la importancia se guarda con ellos.
    indice = carpeta / 'model.safetensors.index.json'
    if indice.exists():
        nombres = list(json.loads(indice.read_text())['weight_map'])
    else:
        from safetensors import safe_open
        nombres = [n for f in carpeta.glob('*.safetensors') for n in safe_open(str(f), 'pt').keys()]

    tokenizer = AutoTokenizer.from_pretrained(str(carpeta))
    modelo = AutoModelForCausalLM.from_pretrained(str(carpeta), dtype=torch.bfloat16, attn_implementation='eager').eval()
    n_capas = modelo.config.get_text_config().num_hidden_layers
    capas = next(m for m in modelo.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n_capas)
    dentro = {id(p) for p in capas.parameters()}
    for p in modelo.parameters():
        if id(p) not in dentro:
            p.data = p.data.float()
    # Cada capa pasa a fp32 mientras calcula y luego vuelve a sus pesos bf16 de siempre, los del
    # fichero mapeado: convertirla de vuelta haría una copia por capa (el 12B no cabría en 30 GB).
    guardados = {}
    def a_fp32(m, e):
        guardados[id(m)] = [(p, p.data) for p in m.parameters()]
        for p, d in guardados[id(m)]:
            p.data = d.float()
    def de_vuelta(m, e, s):
        for p, d in guardados.pop(id(m)):
            p.data = d
    for capa in capas:
        capa.register_forward_pre_hook(a_fp32)
        capa.register_forward_hook(de_vuelta)

    # Una suma de x² y una cuenta de filas por cada lineal de las capas y por la cabeza.
    sumas, filas, peso_de = {}, {}, {}
    def sufijo(modulo):
        partes = modulo.split('.')
        return '.'.join(partes[partes.index('layers'):]) if 'layers' in partes else partes[-1]
    # Solo las capas del texto y la cabeza: un modelo multimodal trae también las de sus torres.
    del_texto = {id(m) for m in capas.modules()}
    lineales = [(n, m) for n, m in modelo.named_modules() if isinstance(m, torch.nn.Linear)
                and (id(m) in del_texto or n.endswith('lm_head'))]
    for nombre, modulo in lineales:
        buscado = sufijo(nombre) + '.weight'
        candidatos = [k for k in nombres if k == buscado or k.endswith('.' + buscado)]
        if nombre.endswith('lm_head'):
            candidatos = [k for k in nombres if k == 'lm_head.weight']
            if not candidatos:
                continue                  # cabeza compartida con el embedding: no es otra matriz
        candidatos = [k for k in candidatos if '.visual.' not in k and not k.startswith('mtp')]
        # Las torres de visión y audio (Gemma) también tienen `layers.N…`: manda el texto.
        if len(candidatos) > 1:
            candidatos = [k for k in candidatos if 'language_model' in k] or candidatos
        if len(candidatos) != 1:
            raise SystemExit('%s: no sé qué peso del checkpoint es (%s)' % (nombre, candidatos))
        peso_de[nombre] = candidatos[0]
        def gancho(m, entrada, _salida, nombre=nombre):
            x = entrada[0].detach().double().reshape(-1, entrada[0].shape[-1])
            sumas[nombre] = sumas.get(nombre, 0) + (x * x).sum(0)
            filas[nombre] = filas.get(nombre, 0) + x.shape[0]
        modulo.register_forward_hook(gancho)

    # Los textos, en documentos.
    ids = []
    for fichero in sorted(Path(args.textos).glob('*.txt')):
        ids += tokenizer.encode(fichero.read_text(), add_special_tokens=False)
    ids = ids[:args.tokens]
    documentos = [ids[i:i + args.doc] for i in range(0, len(ids), args.doc)]
    # Si el modelo tiene <bos> (Gemma), cada documento empieza por él, como en el uso real: sin él
    # las activaciones de las primeras posiciones no son las de verdad. Qwen no tiene.
    if tokenizer.bos_token_id is not None:
        documentos = [[tokenizer.bos_token_id] + d for d in documentos]
    for i, doc in enumerate(documentos):
        modelo(torch.tensor([doc]), use_cache=False)
        print('documento %d/%d (%d tokens)' % (i + 1, len(documentos), len(doc)), flush=True)

    for nombre, total in sumas.items():
        media = (total / filas[nombre]).float().numpy().astype('<f4')
        media.tofile(salida / (peso_de[nombre] + '.f32'))
    print('%d matrices, %d tokens, en %s' % (len(sumas), len(ids), salida))


if __name__ == '__main__':
    main()
