# Héctor convert v10

Conversor de modelos a HNFv10, el formato que carga el motor
[Héctor](https://github.com/andres-agv/Hector-engine-v1.1). Lee checkpoints de Hugging Face
(safetensors), cuantiza cada grupo de matrices al escalón que se le pide y escribe un
contenedor con los pesos, el tokenizer, la configuración, la plantilla del chat y, si se
pide, la torre visual. Lo que describe al modelo va en el fichero: el motor lo lee, no lo
lleva escrito.

## Qué convierte

| Familia | `model_type` | Notas |
|---|---|---|
| Gemma 4 | cualquier otro | MoE 26B (`text_config.enable_moe_block`), densos E2B y E4B con su torre visual, y el 12B («unified», con su embebedor de imagen sin torre) |
| Qwen3.5 / 3.6 | `qwen3_5`, `qwen3_5_moe` | densos y MoE (35B-A3B), con `--vision` |
| Qwen4 MoE | `qwen4_moe` | hyper-connections, PLE de n-gramas y su tabla, indexador QSA |
| FLUX.2 [klein] | `Flux2KleinPipeline` (diffusers) | generación de imagen: codificador Qwen3, DiT y VAE ([§18](docs/HNFV10.md)) |
| Qwen-Image-2.1 («hex-image») | `QwenImage21Pipeline` (diffusers) | generación de imagen: codificador Qwen3-VL, DiT, VAE y torre de visión ([§19](docs/HNFV10.md)) |
| Qwen-Image-2512 | `QwenImagePipeline` (diffusers) | generación de imagen con la LoRA Lightning fusionada y la modulación en tablas ([§22](docs/HNFV10.md)) |
| Wan 2.2 T2V-A14B e I2V-A14B | `WanPipeline`, `WanImageToVideoPipeline` (diffusers) | vídeo desde texto (T2V) o desde una foto y texto (I2V) en 4 pasos: UMT5-XXL, los dos DiT con sus LoRA fusionadas y la modulación en tablas, y el VAE ([§27](docs/HNFV10.md)) |
| Inkling 2 Mini | `inkling2_loop` | texto y visión; expertos NVFP4/MXFP8 tal cual (`experts=original`) o recuantizados ([§23](docs/HNFV10.md)) |
| Muse Glimmer 1.5 30B INT4 | `muse_glimmer` | texto, visión y borrador DFlash-2; los pesos INT4 oficiales tal cual, sin opciones de formato ([§29](docs/HNFV10.md)) |
| MiniCPM5 MoE | `minicpm5_moe` | texto; los expertos sueltos del checkpoint se juntan, importancia por experto ([§24](docs/HNFV10.md)) |

Cualquier tensor del checkpoint que la conversión no conoce la para: un modelo al que le
falta una pieza no se convierte.

## Compilar

```bash
cargo build --release
```

Deja `target/release/hnf10` (el conversor) y `target/release/escalones` (curva de tamaño y
error de los formatos sobre pesos reales).

## Uso

```bash
target/release/hnf10 convert --model <checkpoint/> --out modelo.v10.hnf [opciones]
target/release/hnf10 info modelo.v10.hnf
target/release/hnf10 verify modelo.v10.hnf
```

En las familias Qwen el formato se elige por grupos con `--escalones grupo=escalón,…`:

| Grupo | Qué es | Escalones |
|---|---|---|
| `emb`, `head` | embedding y cabeza | `fp16`, `hq8`, `hq52`, `hq44` |
| `attn`, `lin`, `mlp` | atención, DeltaNet y MLP (o experto compartido) | ídem |
| `experts` | expertos del MoE | `fp16`, `hq44` |
| `ple` | tabla de n-gramas del Qwen4 | `fp16`, `q8`, `iq4nl` (bloques de 32) |
| `mixers` | mezcladores del Qwen4 (`down` y `up` de sus hyper-connections) | `fp16`, `hq8` |
| `todo` | todos menos `experts`, `ple` y `mixers` | |

Sin `--escalones`, todo en FP16. Con `--importance <dir>` lo que va en HQ44 o HQ52 se cuantiza
con la importancia por columna de cada matriz, que captura `scripts/importancia.py` con transformers
sobre unos textos de calibración (no los que se vayan a usar para evaluar). En el Qwen3.5 9B
todo en HQ44 da de 2 a 4 puntos más de acierto con el mismo tamaño (docs/HNFV10.md §17).

El Qwen4 35B-A3B en unos 34,4 GB:

```bash
target/release/hnf10 convert --model Qwen4-35B-A3B/ --out qwen4-35b-a3b.v10.hnf \
    --escalones todo=hq8,mixers=hq8,head=hq44,experts=hq44,ple=iq4nl --vision --threads 14
```

Un HNF ya convertido puede pasar a HQ8 lo que lleva en FP16 sin el checkpoint. Lo demás se copia byte a
byte, así que un modelo refinado conserva su refinado (docs/HNFV10.md §25):

```bash
target/release/hnf10 requantize --from qwen4.v10.hnf --to qwen4-mixers8.v10.hnf --escalones mixers=hq8
```

En FLUX.2 los grupos son `text` (codificador), `dit` (bloques del DiT), `io` (el resto del DiT) y
`todo`; el VAE va siempre en FP16. La carpeta es la del checkpoint de diffusers:

```bash
target/release/hnf10 convert --model FLUX.2-klein-4B/ --out flux2-klein-4b-hq8.v10.hnf --escalones todo=hq8
```

Para tarjetas de 8 GB, codificador y bloques del DiT en HQ44 (4,4 GB en vez de 7,6; a ojo, la
misma calidad):

```bash
target/release/hnf10 convert --model FLUX.2-klein-4B/ --out flux2-klein-4b-hq44.v10.hnf \
    --escalones todo=hq8,text=hq44,dit=hq44
```

Los dos están publicados en
[hex-community/flux2-klein-4b](https://huggingface.co/hex-community/flux2-klein-4b).

Qwen-Image-2.1 («hex-image», licencia Qwen Research: uso no comercial) usa los mismos grupos;
la torre de visión y el VAE van siempre en FP16:

```bash
target/release/hnf10 convert --model Qwen-Image-2.1-Turbo/ --out hex-image-2.1-turbo-hq8.v10.hnf --escalones todo=hq8
target/release/hnf10 convert --model Qwen-Image-2.1-Turbo/ --out hex-image-2.1-turbo-hq44.v10.hnf \
    --escalones todo=hq8,text=hq44,dit=hq44
```

Qwen-Image-2512 se convierte con su LoRA Lightning (`--lora`, `--pasos 8`): la LoRA va fusionada y
la modulación, que solo depende del paso, va calculada en tablas para esos pasos (un tercio menos de
DiT). Mismos grupos que FLUX.2 y un escalón más, `hq31_g16` (3,75 bits):

```bash
target/release/hnf10 convert --model Qwen-Image-2512/ --out qwen-image-2512.v10.hnf \
    --lora Qwen-Image-2512-Lightning/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors --pasos 8 \
    --escalones todo=hq8,text=hq44,dit=hq31_g16
```

Wan 2.2 (T2V-A14B e I2V-A14B) se convierte con sus dos LoRA de 4 pasos (lightx2v), las dos en una carpeta. Grupos
`text`, `high`, `low`, `dit` (los dos DiT) e `io`. El codificador va en HQ8: en HQ44 el vídeo cambia más
de escena. La receta da a cada tipo de matriz y tramo de bloques su escalón
(`dit.<matriz>.<tramo>=<escalón>`): casi todo el error está en los 15 primeros bloques. La importancia sale de `tools/wan22/wan22_sensibilidad.py`
del motor. El I2V va con la misma receta, sus LoRA y su importancia; el 5B no se convierte:

```bash
target/release/hnf10 convert --model Wan2.2-T2V-A14B/ --out wan2.2-t2v-a14b.v10.hnf \
    --lora Wan2.2-T2V-A14B/lora-4pasos --importance importancia/ \
    --escalones "$(cat recetas/wan22-t2v-a14b.txt)"
```

Inkling 2 Mini va con sus nombres originales (`model.llm.*`) y sus grupos son `emb`, `head`, `attn` y
`experts` (`fp16`, `hq44` u `original`). Con `original` los expertos van en NVFP4/MXFP8 tal como los
publica su autor, sin recuantizar; el motor los descomprime sin los tensor cores FP4, así que el HNF va
en todas las series RTX. Es lo que se publica: recuantizarlos a HQ44 los aparta un 5,9 %.
`mxfp8_gate_up=hq52` recuantiza solo el `gate_up` de las cuatro capas que vienen en MXFP8 (8,25 bits) a
HQ52, 0,8 GB menos. La torre de visión va siempre, en FP16:

```bash
target/release/hnf10 convert --model Inkling-2-Mini/ --out inkling-2-mini.v10.hnf \
    --escalones todo=hq8,experts=original,mxfp8_gate_up=hq52
```

MiniCPM5 MoE (`openbmb/MiniCPM5-15B-A2.5B`) elige escalón por grupos como Qwen3.5 (`emb`, `head`, `attn`,
`mlp`, `mlp_down`, `experts`), con `--importance` y `--experts-down-hq52`. La importancia, con la de cada
experto por separado, la saca `tools/minicpm5/minicpm5_importancia.py` del motor (capa a capa: el modelo
en BF16 no cabe en 30 GB de RAM):

```bash
target/release/hnf10 convert --model MiniCPM5-15B-A2.5B/ --out minicpm5-15b-a2.5b.v10.hnf \
    --escalones todo=hq44,head=hq8,experts=hq44 --importance importancia/
```

Gemma 4 elige formato con sus propias opciones (`--compacto`, `--ple`, `--embedding`,
`--attention`, `--attention-v`, `--mlp`, `--importance`, `--experts-down-hq52` (el `down` de los
expertos del 26B en HQ52 en las capas que se digan), `--like` para repetir la receta de otro HNF); ver
`hnf10 convert --help`. Otras órdenes: `migrate` (HNFv9 a v10), `add-vision`, `requantize`, `sampling` (escribe el
muestreo del fabricante en un HNF ya convertido, sin tocar los pesos; docs/HNFV10.md §26), `add-lora` y `remove-lora`
(guardan en un HNF ya convertido una LoRA que solo toque la cabeza, o la quitan; §28), `compare` y,
para herramientas que modifican pesos, `begin-edit`, `seal` y `repair`. `begin-edit --touch` dice qué tensores
puede cambiar la herramienta, por trozos de su nombre y separados por comas (`--touch .m,.attn.,.lin.` para
`qwen35_refine --attn 1` del motor); `seal` se niega si cambió cualquier otro.

## Añadir una familia

Lo que tiene que llevar la conversión de una familia nueva para que el HNF quede completo:

1. **Nombres**: cada tensor del checkpoint con su nombre canónico, y una lista de los que se
   dejan fuera a propósito; cualquier otro, error.
2. **Recuento**: cuántos tensores tiene que haber según la configuración, y qué trae cada capa.
3. **Configuración**: lo que el motor necesita y no se ve en los tensores, como propiedades.
4. **Tokenizer y plantilla**: el HTF y `chat_template.jinja` tal cual.
5. **Marcas del chat** (`chat_*`, `docs/HNFV10.md` §10) comprobadas contra la plantilla. Sin
   ellas el motor usa las de Qwen3.5. También la marca de imagen (`chat_image`) y, si hay, la de
   audio (`chat_audio`). Si el `tokenizer_config.json` las nombra (Gemma 4), salen de ahí.
6. **Muestreo** del fabricante (`sampling_*`, §26): `sampling::push` toma el del `generation_config.json`.
   Si la ficha del modelo pide otro sin razonar, o no trae ese fichero, se añade con `hnf10 sampling`.
7. **Pruebas** del mapeo y del recuento, y la familia en la tabla de arriba.

## Documentación

- [docs/HNFV10.md](docs/HNFV10.md): el contenedor (cabecera, componentes, tensores, hashes,
  procedencia y propiedades, entre ellas las marcas del chat y el muestreo).
- [docs/HQS_FORMATOS.md](docs/HQS_FORMATOS.md): los formatos de cuantización y cuáles valen.

## Pruebas

```bash
cargo test --release
```

## Licencia

MIT. Ver [LICENSE](LICENSE).
