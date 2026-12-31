# HNFv10: especificación del contenedor

Borrador 1, 2026-11-02. Parte del diseño acordado en
`helios_convert_v9.1/docs/GEMMA4_MOE_CONTAINER_AUDIT.md`: lista de componentes, sin JSON
dentro, dos cabeceras, estados «en curso» y «completo», memoria como fórmula con sus límites,
y para cada hash lo que protege. No es compatible con HNFv9: el motor no lee v9; solo lo lee el
migrador.

Todo es little-endian. Los offsets son siempre absolutos desde el principio del fichero.

## 1. Disposición

| Zona | Offset | Tamaño |
|---|---|---|
| Cabecera A | 0 | 512 |
| Cabecera B | 512 | 512 |
| Payloads de los componentes | desde 4096 | cada uno alineado según declare, al menos 4096 |
| Metadatos | detrás de los payloads, alineados a 4096 | variable |

Las dos cabeceras ocupan un sector cada una. Los metadatos nuevos se escriben siempre detrás
de lo último escrito, nunca encima: así una escritura a medias no estropea el estado válido.

## 2. Cabecera (512 bytes)

| Offset | Tipo | Campo |
|---:|---|---|
| 0 | u8[8] | magic `HNFv10\0\0` |
| 8 | u16 | major = 10 |
| 10 | u16 | minor = 0 |
| 12 | u32 | tamaño de la cabecera = 512 |
| 16 | u64 | secuencia; la mayor válida manda |
| 24 | u32 | estado: 1 completo, 2 en curso |
| 28 | u32 | reservado, 0 |
| 32 | u64 | offset de los metadatos |
| 40 | u64 | tamaño de los metadatos |
| 48 | u8[16] | xxh3-128 de los metadatos |
| 64 | u64 | tamaño del fichero que esta cabecera da por bueno |
| 72 | u8[16] | identidad del fichero (§6) |
| 88 | u8[420] | reservado, 0 |
| 508 | u32 | CRC32 de los bytes 0–507 |

### Lectura

1. Se leen las dos cabeceras. Una es válida si su magic, su versión y su CRC cuadran, el
   fichero mide al menos `tamaño del fichero` y el xxh3-128 de sus metadatos coincide.
2. Se elige la válida con mayor secuencia. Si ninguna es válida, el fichero se rechaza.
3. Si la elegida dice «en curso», el fichero se rechaza aunque la otra diga «completo»: los
   pesos pueden haber cambiado ya. Solo una herramienta de reparación puede tocarlo (§7).

### Escritura

- **Solo metadatos** (sellar, añadir procedencia): metadatos nuevos al final, `fsync`;
  cabecera inactiva con secuencia + 1, estado completo, `fsync`.
- **Pesos en el sitio** (refinar sobre el propio fichero): metadatos con el paso «en curso» y la
  lista de tensores afectados, `fsync`; cabecera inactiva, estado en curso, `fsync`; pesos,
  `fsync`; metadatos con el paso cerrado y los hashes nuevos, `fsync`; cabecera inactiva,
  estado completo, `fsync`.

## 3. Metadatos

Empiezan con una tabla de secciones:

| Offset | Tipo | Campo |
|---:|---|---|
| 0 | u8[4] | magic `HNFM` |
| 4 | u32 | versión = 1 |
| 8 | u32 | número de secciones |
| 12 | u32 | reservado |
| 16 | {u32 tipo, u32 reservado, u64 offset, u64 tamaño}[n] | offsets relativos al inicio de los metadatos |

Tipos de sección:

| Tipo | Nombre | Contenido |
|---:|---|---|
| 1 | STRINGS | cadenas UTF-8 seguidas; se citan como {u32 offset, u32 longitud} dentro de esta sección |
| 2 | COMPONENTS | tabla de componentes (§4) |
| 3 | TENSORS | índice de tensores (§5) |
| 4 | MEMORY | fórmulas de memoria (§8) |
| 5 | PROVENANCE | pasos de procedencia (§9) |
| 6 | PROPERTIES | propiedades tipadas por componente (§10) |

Una sección de tipo desconocido se ignora si su bit de opcional (31) está activo; si no, el
fichero se rechaza.

## 4. Componentes

Cada entrada (100 bytes):

| Campo | Tipo |
|---|---|
| id | u32, único en el fichero |
| tipo | u32: 1 texto, 2 visión, 3 audio, 4 vídeo, 5 difusión (genera imagen), 6 autoencoder de imagen, 7 borrador para el decode especulativo (§29), 16 tokenizer, 17 configuración, 18 plantilla, 19 LoRA de la cabeza (§28) |
| flags | u32: bit 0 obligatorio |
| nombre | cadena |
| payload | u64 offset, u64 tamaño, u32 alineación |
| bytes de pesos en GPU | u64 |
| fórmula de memoria | u32, índice en MEMORY o 0xFFFFFFFF |
| primer tensor, número de tensores | u32, u32 |
| depende de | u32, id de otro componente o 0xFFFFFFFF (la visión depende del texto) |
| compuesto | u8[16], xxh3-128 de sus entradas de TENSORS en orden (§6) |
| hash de bytes | u8[16], xxh3-128 del payload si no tiene tensores (tokenizer, plantilla, configuración) |

El tokenizer es HTF3 tal cual. La configuración es el bloque binario de hints actual (magic
`TNIH`, GM4X y GM4V) tal cual. La plantilla son los bytes UTF-8 exactos del `chat_template.jinja`.

## 5. Tensores

Cada entrada (128 bytes):

| Campo | Tipo |
|---|---|
| nombre canónico | cadena |
| componente | u32 |
| capa | i32, −1 si no es de una capa |
| dtype | cadena (`hq44`, `hq8`, `fp16`…; antes del 2026-12-06, con K: `hq44k_g16`, `hq8k`, que los lectores aceptan) |
| rango | u32 |
| forma física | u64[4] |
| columnas lógicas de la última dimensión | u64 (relleno de GM4X) |
| offset, tamaño | u64, u64, absolutos |
| expertos | u32: 0 si no es MoE; si no, la primera dimensión, con salto = tamaño / expertos |
| hash de bytes | u8[16], xxh3-128 |
| origen | cadena: nombre en el checkpoint |
| hash del origen | u64, xxh3-64 de los bytes de origen (como hoy en `source_tensors`) |

La capa y el componente son campos: nadie los deduce del nombre.

## 6. Hashes

| Hash | Sobre qué | Se comprueba |
|---|---|---|
| CRC32 de cabecera | bytes 0–507 | siempre |
| xxh3-128 de metadatos | toda la región de metadatos | siempre |
| Compuesto por componente | xxh3-128 de la concatenación, en orden, de (offset, tamaño, hash de bytes) de cada tensor | siempre: sale de los metadatos |
| Hash de bytes por tensor | sus bytes | bajo demanda (`--verify`), y siempre en las herramientas que los modifican |
| Hash de bytes de un recurso | tokenizer, configuración, plantilla | siempre, al abrir (pocos MB); desde la auditoría del 2026-11-03 |
| Identidad del fichero | xxh3-128 de (hash de metadatos sin la procedencia, compuestos de todos los componentes) | entrada y salida de cada paso de procedencia |

La identidad excluye la procedencia: añadir un paso de sellado no cambia qué es el modelo.
Detectan corrupción, no manipulación.

## 7. Reparación

Si la cabecera más reciente dice «en curso», `hnf10 repair` recalcula los hashes de los tensores
afectados. Si todos coinciden con los antiguos, la escritura no llegó a empezar: se cierra el
paso como cancelado. Si todos coinciden con los nuevos, terminó: se cierra como completo. En
cualquier otro caso el fichero no se puede reparar y hay que regenerarlo.

`begin-edit --touch` acepta varios textos, separados por comas, y marca los tensores cuyo nombre contiene alguno. Cada
uno tiene que tocar algo; si no, no se copia nada. `seal`, `repair` y `verify` leen por trozos de 16 MiB: su RAM no depende
del tamaño de los tensores.

## 8. Memoria de trabajo

Cada fórmula: bytes fijos y una lista de términos {variable u32, exponente u32, coeficiente
f64}, más el máximo admitido de cada variable que use. Variables: 1 tokens de contexto, 2
imágenes, 3 parches por imagen, 4 tokens por bloque de prefill. Ejemplo: la atención de la torre
visual lleva un término en parches² (cabezas × parches² × 2 bytes por imagen). El cargador evalúa
la fórmula con sus parámetros y rechaza lo que pase de los máximos. En lugar de términos, un
componente puede declarar una cota fija calculada en el máximo admitido.

## 9. Procedencia

Lista ordenada de pasos. Cada paso:

- tipo: convertir, capturar importancia, refinar, sellar, migrar, añadir componente (6),
  recuantizar (7), escribir el muestreo (8), poner o quitar una LoRA (9);
- estado: completo, en curso o cancelado;
- herramienta, versión y commit;
- identidad de entrada y de salida;
- huella de la calibración;
- tensores afectados;
- parámetros como propiedades tipadas (§10).

Para el 26B refinado, el migrador escribe cuatro pasos: conversión, captura de importancia,
refinado y migración. Los valores salen del `refinement` de `hnf-seal` y del manifiesto v9.

## 10. Propiedades tipadas

Pares {clave: cadena, tipo: u8, valor}. Tipos: 1 bool (u8), 2 entero (i64), 3 real (f64), 4
cadena, 5 bytes (u32 longitud + datos). Sirven para parámetros de procedencia y para los campos
de configuración que todavía no tienen sitio en `TNIH`. Cada clave tiene una sola autoridad: si
está en `TNIH`, no puede repetirse aquí.

Las marcas del chat son cadenas de la configuración: la familia Qwen3.5 y el Qwen4 desde el
2026-12-05, y Gemma 4 desde el 2026-12-07. Con ellas el motor escribe una conversación cuando no
le llega formateada con la plantilla Jinja; sin ellas usa las de la familia Qwen3.5, que eran las
que llevaba escritas. El conversor las escribe tras comprobar que la plantilla las usa. Las de
Gemma 4 salen del `tokenizer_config.json` del checkpoint, que las nombra (`sot_token`,
`eot_token`, `soc_token`, `eoc_token`, `image_token`, `audio_token`; `src/chat.rs`). Qwen no las
trae ahí, así que las suyas van escritas en el conversor (`chat_marks` en `src/qwen35.rs`):

| clave | Qwen3.5/3.6 | Qwen4 | Gemma 4 |
|---|---|---|---|
| `chat_turn_open`, `chat_turn_close` | `<\|im_start\|>`, `<\|im_end\|>` | igual | `<\|turn>`, `<turn\|>` |
| `chat_think_open`, `chat_think_close` | `<think>`, `</think>` | igual | `<\|channel>`, `<channel\|>` |
| `chat_assistant_role` | `assistant` | igual | `model` |
| `chat_assistant_thinking` | `<think>\n` | `<think>` | (vacía) |
| `chat_assistant_no_thinking` | `<think>\n\n</think>\n\n` | `<think></think>` | de la plantilla: `<\|channel>thought\n<channel\|>` en el 12B, vacía en E2B y E4B |
| `chat_system_thinking`, `chat_system_no_thinking` | (no hay) | `Reasoning effort is set to high.`, `… off.` | (no hay) |
| `chat_image` | `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` | igual | `<\|image\|>` |
| `chat_audio` | (no hay) | (no hay) | `<\|audio\|>` |

Un turno es `chat_turn_open` + rol + `\n` + contenido + `chat_turn_close` + `\n`.
`chat_assistant_*` va tras el turno que abre la respuesta (`<|im_start|>assistant\n`,
`<|turn>model\n`), con presupuesto para pensar o sin él. Gemma 4 escribe también las vacías: una
clave que falta quiere decir «la de Qwen3.5». En Gemma, `chat_assistant_thinking` va vacía (pensar
se pide con `<|think|>` en el system) y `chat_assistant_no_thinking` es lo que la plantilla escribe
en su bloque `if not enable_thinking` al abrir la respuesta: el 12B, un pensamiento vacío; el E2B
y el E4B, nada. Si ahí hay algo que no es un pensamiento entero, la conversión para. `chat_system_*`, si está, es un turno `system` al
principio de la conversación (Qwen4). Gemma 4 no las lleva: su `<|think|>` va dentro del primer
turno `system`, delante del `system` de la conversación, y eso lo resuelve el motor.

`chat_image` y `chat_audio` son lo que el prompt lleva en el sitio de una imagen o de un audio
(el procesador lo expande luego a los tokens del adjunto). Van con o sin visión: son de la
plantilla, y si el fichero ve lo dice su componente. `add-vision` añade las de Gemma a un HNF que
no las tenga, y la migración desde HNFv9 las escribe si se le da `--template` (lee el
`tokenizer_config.json` de la misma carpeta).

La visión del 12B («unified», embebedor sin torre) va desde el 2026-12-07 como componente VISION
con sus 10 tensores en FP16 y su configuración como **propiedades de ese componente**: `arch` =
`gemma4_unified_vision`, `model_patch_size`, `patch_dim`, `mm_posemb_size`, `num_soft_tokens`,
`text_hidden_size`, `mm_embed_dim`, `output_proj_dims`, `rms_norm_eps`, los ids de imagen (`image`,
`boi`, `eoi`, `pad`) y el resto de los hints del embebedor. No lleva registro binario de visión en
el TNIH: la ficha binaria es la de la torre del E2B y no sabe describirlo. El motor pone las
propiedades de un componente VISION en la configuración de visión, y las de AUDIO en la de audio
(`open_hnf10`); con un motor anterior a ese cambio un 12B con visión no abre, porque
`rms_norm_eps` quedaría dos veces en la configuración del texto.

## 11. Inventario de la configuración del 26B (2026-11-02)

Héctor lee primero los hints binarios y después aplica encima el objeto `text` del JSON: no es
un plan de reserva. De las 37 claves de `text`:

- **15** las trae también el binario y el JSON las sobrescribe con el mismo nombre: `arch`,
  `attention_type`, `dtype`, `head_dim`, `hidden_size`, `intermediate_size`,
  `mlp_activation`, `mlp_type`, `norm_type`, `num_attention_heads`, `num_hidden_layers`,
  `num_key_value_heads`, `rms_norm_eps`, `tie_word_embeddings`, `vocab_size`.
- **1** solo existe en el JSON: `final_logit_softcapping`. Hoy funciona porque el motor usa 30
  por defecto, que es el valor del 26B. En HNFv10 va como propiedad tipada de la configuración
  hasta que `TNIH` tenga su campo.
- **21** no las lee el motor: son descripción, ya presente en GM4X, o procedencia.

Antes de que el migrador dé por buena la configuración hay que comprobar que, para las 15
claves repetidas, el valor del binario coincide con el del JSON. Si no coinciden, hoy manda el
JSON, y esa es la configuración efectiva que el HNFv10 tiene que reproducir.

## 12. Primera migración: Gemma 4 26B refinado (2026-11-03)

Migrado con `hnf10 migrate`, desde el HNFv9 sellado que cargaba HEXOS
(`gemma4-26b-moe-dense-hq8-hector-refined`), en 1,5 minutos.

- **Configuración:** la configuración de texto que regenera `TextModelConfigBin::from_json`
  desde el JSON coincide byte a byte con la de `TNIH`, y los flags de modalidad coinciden.
  `final_logit_softcapping` pasa a propiedad tipada de la configuración (30).
- **Pesos:** los 657 tensores, el tokenizer y la configuración son idénticos byte a byte al v9.
  `hnf10 verify` recalcula todos los hashes en 14 s.
- **Plantilla:** `chat_template.jinja` entra como componente opcional, con sus 18.683 bytes.
- **Procedencia:** cinco pasos. Conversión, captura de importancia, refinado y sellado salen
  del manifiesto v9; el último es la migración.
- **Motor:** Héctor lee HNFv10 (`src/hnf10.cpp`).
  - `helios_model_probe` da la misma salida con el v9 y con el v10.
  - `hnf_config_dump` muestra la configuración efectiva. Solo difieren:
    - las claves que solo traía el JSON y que el motor no lee;
    - `mlp_activation`: `gelu_new` en v9, porque el JSON se aplicaba encima, y `gelu` en v10,
      porque `TNIH` no distingue las dos. El motor envía las dos al mismo kernel `add_gelu`.
      Si algún modelo necesita la `gelu` exacta, hará falta un campo en `TNIH`.
  - **Regresión de logits:** 5 casos del conjunto final, unos 646 MB de logits, idénticos bit a
    bit entre v9 y v10 con el mismo `tune.cache`.
- HEXOS carga el HNFv10 desde el 2026-11-03:
  `helios_convert_v10/output/gemma4-26b-moe-dense-hq8-gptq.v10.hnf`, con su `.sha256`.

## 13. Cadena completa en HNFv10 (2026-11-03)

Desde safetensors, sin el v9.1 ni scripts:

1. `hnf10 convert --dense-hq8 --importance importancia-hector-v1`: frente al HNFv10 de HEXOS,
   597 tensores iguales, 60 tensores HQ44 de expertos con la misma rejilla (cabeceras de bloque
   idénticas; solo cambian los códigos, que en aquel están refinados), y tokenizer,
   configuración y plantilla iguales.
2. `hnf10 begin-edit` sobre esa conversión, `hnf_refine` de las 30 capas en 41 minutos y
   `hnf10 seal --record`: 60 tensores cambiados.
3. `hnf10 compare` con el HNFv10 de HEXOS, recalculando antes los bytes de los dos: **657
   tensores iguales**, mismos descriptores e inventario, y tokenizer, configuración y plantilla
   iguales.

La cadena reproduce el modelo bit a bit.

Desde el 2026-11-03 la cadena es un solo comando, `scripts/regenerar-26b.sh`, que incluye la visión.
Las entradas (calibración e importancia de Héctor, 54 MB con su SHA256SUMS) están en el NAS, en
`compartido/modelo-26b/regeneracion/`. Primera ejecución: 60 minutos (13 de conversión, 41 de
refinado, 2 de visión). Frente al canónico de HEXOS, **1013 tensores iguales** (657 de texto y 356
de visión), con tokenizer, configuración y plantilla iguales. El fichero no es idéntico byte a
byte, porque la conversión directa alinea cada tensor a 4 KiB y el canónico conserva la
disposición del v9 del que se migró. Por eso cambian los offsets y la identidad, pero no ningún
peso.

## 14. Independiente del v9.1 (2026-11-03)

`helios_convert_v10` ya no depende de `helios_convert_v9.1`. Los módulos que usa (codificadores
`hqs`, `mapping`, `safetensor`, el tokenizer `htf`, la configuración binaria `hints`,
`dictionary`, `base_id` y el plan `moe_experimental`) se trajeron tal como estaban en el commit
`79835e4` de la rama `gemma4-26b-moe`, sin el escritor HNFv9 ni sus binarios. Desde aquí
evolucionan en el v10. El v9.1 queda como pieza histórica y no se vuelve a tocar. Cuando el conversor v10 funcione de punta a punta y Héctor
esté integrado y probado solo con HNFv10 (incluidos los HNF de prueba del motor regenerados en v10), se
quitará toda referencia al v9.1: la ruta v9 del cargador de Héctor y el uso de HNFv9 en las
herramientas. Decisión de Andrés, 2026-11-03. Pruebas: 62
de los módulos traídos y 6 del contenedor.

Pendiente:
- Revisión de GPT (2026-11-03) corregida: las confirmaciones van en una `Session` con cerrojo exclusivo
  y comprueban en disco la secuencia vigente; cada tensor debe estar en exactamente un rango de
  componente y dentro de la zona de payloads; las fórmulas de memoria se validan (variables, exponentes,
  coeficientes y máximos). Lo mismo en el lector del motor.
- Segunda revisión de GPT (2026-11-03) corregida:
  - `seal` y `repair` comprueban también el hash del tokenizer, la configuración y la plantilla
    antes de cerrar;
  - el índice rechaza nombres repetidos, dtypes desconocidos, tamaños que no cuadran con dtype y
    forma, y más columnas lógicas que físicas, también en el lector del motor;
  - `compare` exige el mismo inventario en los dos sentidos y los mismos descriptores, y antes de
    comparar recalcula los hashes de los bytes de los dos ficheros.
- Hecho desde entonces: `hnf_refine` solo trabaja sobre HNFv10 (`hnf10 begin-edit` y `hnf10 seal`),
  `hnf10 convert` convierte de safetensors a HNFv10, las pruebas del motor fabrican sus HNFv10 con
  `tests/hnf10_test_writer.hpp` y el motor ya no lee HNFv9 (retirada del v9, 2026-11-03).

## 15. Visión del 26B (2026-11-03)

`hnf10 add-vision --from texto.v10.hnf --model checkpoint/ --to salida.v10.hnf` copia el HNF de
texto con sus mismos bytes y le añade la torre visual como componente VISION opcional, que depende
del texto. El 26B refinado gana visión sin volver a convertir ni a refinar: los 657 tensores de
texto, el tokenizer y la plantilla salen idénticos (`hnf10 compare`), y el TNIH solo cambia en los
campos de cabecera que apuntan a la visión (VisionModelConfigBin y GM4V van detrás, alineados a 32).
Con `append_vision` sale el mismo TNIH que construyéndolo de una vez con texto y visión.

- **Torre:** 27 capas de 1152, 16 cabezas con head_dim 72, sin clamps aprendidos, con
  `standardize`. Son 356 tensores en FP16 (1,15 GB). `std_bias` y `std_scale` son reales en el
  checkpoint (bias hasta ±5·10⁴) y van como `vision.projector.std_bias` / `std_scale`, que tienen
  que entrar exactos en FP16 o la conversión falla. El 2 % de los valores de los pesos son
  subnormales en FP16; su número queda en la procedencia (`fp16_inexact_values`).
- **Memoria:** la fórmula del componente (variable 3, parches por imagen, máximo 2520; variable 2,
  una imagen) da 330 MB de trabajo en el máximo: lineal por parche más las puntuaciones de
  atención en parches². Medido en el motor: 1,15 GB de pesos y 352 MB de trabajo con cuBLAS.
- **Atención del decoder:** `use_bidirectional_attention = "vision"` va como propiedad tipada de la
  configuración: los soft tokens de una imagen se ven entre sí en las capas deslizantes.
- **Fidelidad:** contra el oráculo FP32 de transformers 5.22 (`tools/gemma4_vision_oracle.py` del
  motor), NRMSE 0,05 % tras la capa 0, 1,2 % tras la 26 y 1,06 % en la salida proyectada
  (correlación 0,99994). El residual de la torre no pasa de ±2512 y cabe en FP16. El pool sí pasa
  del rango FP16 (−68 875), por eso se estandariza en FP32 antes de bajar a FP16.
- **Reparto:** el motor guarda en la GPU 1 el sitio que pide la visión (pesos más fórmula en el
  máximo) antes de colocar capas de texto: quedan 18 capas en la 4070 Ti y 12 en la 2080 Ti. La
  torre corre en la 2080 Ti y el prefill de la imagen cruza las dos GPUs.
- **Colocación (auditoría de GPT, 2026-11-03):** el motor decide con `gemma4_placement` y tres
  estados explícitos: entra en la principal, se reparte (con `boundary` 0 válido: todas las capas
  en la secundaria) o no cabe, con error antes de cargar nada. La torre va a la principal si cabe
  junto al texto. Si el texto cabe entero en la principal y la torre sola en la secundaria, cada
  uno va a su tarjeta sin repartir capas. Si no, el texto se reparte y la torre va a la
  secundaria. Si la torre no cabe en ningún sitio, el modelo abre solo con texto y no anuncia
  visión. Los modelos con KV compartido (E2B, E4B) nunca reparten el texto: sus últimas 18 capas
  leen el KV de capas anteriores. Con la 2080 Ti de principal, el E4B q8 va entero con su torre a
  16k, con la torre sola en la 4070 Ti a 32k y 48k, y a partir de 64k no cabe y lo dice al abrir. El E4B, en la 4070 Ti, va entero con su torre;
  el 26B sigue repartido 17+13 con la torre en la 2080 Ti.
- **Texto sin cambios:** en el conjunto final de 40 documentos, el HNF con visión da con 20 capas
  en la 4070 Ti la misma KL que el refinado sin visión, documento a documento (0,5404). Con el
  reparto de HEXOS (18 + 12) da 0,5405 / 0,5795 / argmax 0,793, que es ruido de pasar una capa más
  a la 2080 Ti.
- **Copia de seguridad:** en el NAS, `compartido/modelo-26b/`, con su `.sha256` verificado. Es el
  único HNF del 26B que queda allí.

Pendiente:
- Medir en el decoder si la imagen cambia algo frente a la referencia (solo hay oráculo de la torre).
- Mantener cargada la visión entre imágenes (hoy se carga y descarga por turno salvo con
  `HELIOS_VISION_MMAP=1`).

## 16. Gemma 4 densa: E4B (2026-11-03)

`hnf10 convert --model gemma-4-E4B-it/ --out salida.v10.hnf --vision` reconoce que no es MoE y usa
la conversión densa (`src/gemma4_dense.rs`). Su único perfil por ahora, el compacto, pone en HQ8
toda matriz con columnas múltiplo de 256: atención, MLP, embedding, la tabla PLE (262144 × 10752)
y sus proyecciones. Las normas y los escalares van en FP16. HQ8 sustituye al HQ62 con el que se
convertía el E4B en el v9.1. La torre visual va en el mismo paso (`vision::Tower`, la misma pieza
que `add-vision`). Sus clamps aprendidos son escalares y se guardan como `[1]`, porque HNFv10 no
admite rango 0. El audio todavía no se convierte: el motor no tiene adaptador de audio para el E4B.

- Checkpoint `google/gemma-4-E4B-it`, revisión `ee0ef6023621cff504d758262d4e04895a5af4a2`.
- 51 segundos de conversión. 719 tensores de texto (8,0 GB) y 659 de visión (339 MB).
- En Héctor, en una sola GPU y sin reparto: carga en 7 s, decodifica a unos 70 tok/s y describe
  imágenes.
- Frente a transformers en CPU (BF16), en 16 posiciones de 4 documentos del conjunto de
  evaluación: **KL media 0,0017** (máxima 0,0063) y el mismo argmax en las 16.

### Formato por pieza y calibración (2026-11-04)

`--ple hq44|hq52|hq8` elige el formato de la tabla PLE aparte del perfil, e `--importance <dir>`
vale ya en el denso: toma la importancia por columna de cada `mlp.down` de `<dir>/<canónico>.f32`
—la convención del v9.1, con sus `data/hqs_v4/importance-down-e4b`—, comprueba que trae un f32 por
columna y la anota en la propiedad `calibration`. Sin `--importance`, el HQ44 va con importancia 1
en todas las columnas, que es como se convirtió el compacto del 3/11.

Medido en la RTX 5070 Laptop de 8 GB contra transformers 5.15 (bf16, CPU) con el banco de Héctor:
`corpus_narrativa` + `corpus_tecnico`, 1.505 posiciones precedidas de `<bos>`. Sin el `<bos>` los
dos lados ven contextos distintos y la medida no vale (README del banco, regla 3).

| E4B | Tamaño | Coincide con el oficial | McNemar |
|---|---:|---:|---|
| v9.1 HQS v4 (hq53 + MLP HQ44) | 5,14 GB | 85,2 % | — |
| compacto (HQ8 + MLP y PLE HQ44) | 5,47 GB | 89,8 % | p = 3,2e-07 frente al v9.1 |
| compacto con la PLE en HQ52 | 5,82 GB | 90,4 % | p = 0,064 frente al compacto, no concluyente |
| **compacto + importancia** | **5,47 GB** | **91,8 %** | **p = 0,0027 frente al compacto** |

Dos conclusiones. La PLE no era el punto flojo: 0,35 GB por 0,6 puntos que no se sostienen. Y la
importancia da 2,0 puntos **sin cambiar un byte de pesos** (el fichero crece 110 bytes, que son las
propiedades nuevas del manifiesto). Por corpus suelto el efecto es el mismo en los dos —narrativa
89,6 → 91,7 y técnico 90,0 → 92,0— pero con la mitad de posiciones no llega a p < 0,01 en ninguno:
la dirección está confirmada dos veces, la significancia solo en el conjunto.

El corpus de evaluación que se amplíe no puede salir del README de hexos-core: la importancia del
E4B se calibró con sus primeros 2.600 caracteres (`data/hqs_v4/README.md` del v9.1).

### Reparto por pieza, y dos varas que no sirven (2026-11-04)

`--embedding` y `--atencion` bajan a HQ52 las piezas que el perfil deja en HQ8. Medido con el
mismo banco (1.505 posiciones, árbitro oficial), partiendo del compacto calibrado:

| cambio | texto | total | acierto | McNemar frente al calibrado |
|---|---:|---:|---:|---|
| ninguno (compacto + importancia) | 5,12 GB | 5,46 GB | 91,8 % | — |
| embedding a HQ52 | 4,89 GB | 5,23 GB | 91,5 % | p = 0,18, **no concluyente** |
| atención a HQ52 | 4,93 GB | 5,27 GB | 88,6 % | p = 2,8e-07 |
| las dos | 4,67 GB | 5,01 GB | 89,0 % | p = 4,3e-06 |

**El embedding aguanta el recorte y la atención no.** 0,23 GB por 0,3 puntos que no se sostienen,
frente a 0,19 GB por 3,2 puntos que sí. Es la tercera confirmación de la regla del 26B —atención y
MLP compartida no bajan de 8 bits— y explica el salto del v9.1 al compacto.

#### El L2 de los pesos no predice la calidad

`src/bin/escalones.rs` saca la curva tamaño/error sobre pesos reales. Reproduce la tabla de
`HQS_FORMATOS.md` y añade HQ31, que estaba sin medir:

| formato | bits/peso | error L2 |
|---|---:|---:|
| HQ31 | 4,25 | ~11,3 % |
| HQ44 | 4,75 | ~6,0 % |
| HQ52 | 5,75 | ~3,5 % |
| HQ62 | 8,25 | ~1,11 % |
| HQ8 | 8,50 | ~0,56 % |

Dos razones para no usarla como guía del reparto. **El error es el mismo en todos los tensores**
(6,0 % en la atención y 6,1 % en la tabla PLE con HQ44), así que no distingue la pieza sensible de
la que no lo es. Y **la calibración empeora el L2**: la importancia sube el `mlp.down` del 6,05 % al
7,32 % y aun así mejora el modelo 2,0 puntos. Decidir por L2 habría descartado el único cambio
gratis que funcionó.

#### PIQA tampoco discrimina

1.838 preguntas de validación, formato de lm-eval-harness (`"Question: {goal}\nAnswer:"` + `" {sol}"`
con `<bos>`), puntuadas por verosimilitud con `tools/quant_bench/logprob_secuencias.cu` de Héctor:

| modelo | PIQA acc | acc_norm | acierto con el oficial |
|---|---:|---:|---:|
| HQS compacto + importancia | 76,17 % | 76,82 % | 91,8 % |
| HQS compacto + importancia, embedding HQ52 | 76,22 % | 77,04 % | 91,5 % |
| HQS compacto, atención y embedding HQ52 | 76,01 % | 76,71 % | 89,0 % |
| original en bf16, sin cuantizar (100 preg.) | 76,00 % | 78,00 % | — |

**Empatan los cuatro**, incluido el original sin cuantizar: 0,22 puntos entre el mejor y el peor en
`acc`, sobre los 2,8 puntos que separan a los tres cuantizados con el árbitro oficial. Un banco que no distingue bf16
de 4,7 bits no puede guiar un reparto de bits. Las cifras publicadas de PIQA de terceros tampoco
sirven de ancla: con este arnés el original da 76 % donde una ficha de Hugging Face daba 86,02 %, y
el prompt y la normalización mueven eso varios puntos.

El banco completo —ids, árbitro, volcados y guiones— queda en `/home/andres/Documentos/banco-e4b/`
de la máquina de Andrés. Una variante nueva se puntúa en minuto y medio.

#### Rehacer una variante

`info` lista los parámetros del paso de procedencia, que son la receta: perfil, `ple`, `embedding`,
`atencion`, `base_id`, `source_model` y `calibration`. Y `convert --como <hnf>` los lee de un HNFv10
y los reaplica, con los flags explícitos pisando lo que diga el fichero, así que una variante se
rehace sin acordarse de nada:

```bash
hnf10 convert --model gemma-4-E4B-it/ --out nuevo.v10.hnf --vision --como viejo.v10.hnf
```

Comprobado el 2026-11-04: una conversión con los flags a mano y otra con `--como` sobre la primera
dan el **mismo sha256**. `calibration` guarda ahora la ruta del directorio de importancia y no solo
su nombre, que sin eso `--como` no puede rehacer una variante calibrada; los HNF anteriores a este
cambio llevan el nombre y piden `--importance` a mano, con un mensaje que lo dice.

De paso, el campo de identidad demuestra para qué está: el fichero de prueba y el `emb52` convertido
el día anterior tienen **la misma identidad y distinto sha256**, porque cambió el manifiesto (la
ruta de calibración, 69 bytes) y no los pesos.

## 17. Qwen3.5 9B: escalones e importancia (2026-12-05)

Acierto del token más probable con el prefijo correcto contra transformers en fp32, sobre
`corpus_tecnico` y `corpus_narrativa` del banco de Héctor (583 y 964 posiciones), sin visión
en ningún lado. La importancia se capturó con `scripts/importancia.py` sobre 8.192 tokens de fichas
de modelos, código Python y documentación de Hex-core, ajenos a los dos corpus.

| variante | tamaño | técnico | narrativa |
|---|---:|---:|---:|
| `todo=hq44,mlp=hq31_g16` + importancia | 4,72 GB | 88,9 % | 88,7 % |
| `todo=hq44,mlp=hq31_g16,mlp_down=hq44` + importancia | 4,92 GB | 89,7 % | 90,1 % |
| `todo=hq44` | 5,33 GB | 91,1 % | 89,1 % |
| **`todo=hq44` + importancia** | **5,33 GB** | **93,5 %** | **93,5 %** |
| `todo=hq8,mlp=hq44,head=hq44` | 6,79 GB | 93,5 % | 93,2 % |
| **la misma + importancia** | **6,79 GB** | **94,9 %** | **94,3 %** |
| `todo=hq8,mlp=hq52` | 7,87 GB | 95,7 % | 97,4 % |
| **la misma + importancia** | **7,87 GB** | **97,4 %** | **97,4 %** |
| `todo=hq8` | 9,53 GB | 99,0 % | 98,8 % |

- **La importancia es lo que faltaba**: sube el HQ44 de 2 a 4 puntos (p = 9e-05 en narrativa, 0,07
  en técnico).
- **El refinado GPTQ dentro de la rejilla** (`qwen35_refine` de Héctor, 8.192 tokens) no movió
  nada (p de 0,8 a 1): elige códigos con las escalas que ya puso el conversor. La importancia,
  que elige las escalas, sí.
- **HQ52 con importancia** (2026-12-06): el paso de cada grupo de 8 se elige por error
  ponderado, como en HQ44, con el mismo formato. Sube la HQ5 de 95,7 a 97,4 % en técnico
  (p = 0,021) y la deja igual en narrativa; queda 1,5 puntos por debajo de `todo=hq8`.
- `todo=hq8` es el único sin pérdida.
- **MLP en 3 bits** (2026-12-09, para tarjetas de 6 GB): `hq31_g16` con importancia en la MLP
  pierde 4,7 puntos frente al HQ44 con importancia (p = 2e-04 y 7e-07) y deja el texto en 4,72 GB;
  con 8k de contexto ocupa 4,9 GB de VRAM (el HQ44, 5,5). Dejar el `mlp.down` en HQ44 cuesta 0,2 GB y
  no mejora de forma significativa (p = 0,44 y 0,06). La referencia se recalculó ese día y el HQ44
  dio las mismas cifras que en la tabla.
- Escalones elegidos para el 9B: `todo=hq44` + importancia para 8 GB de VRAM y
  `todo=hq8,mlp=hq52` + importancia para 10-12 GB. Con 8k de contexto ocupan 6,6 y 8,6 GB de
  VRAM medidos en una 4070 Ti; el embedding va en RAM.

## 18. FLUX.2 [klein]: generación de imagen (2026-12-06)

Primera familia que no es un modelo de chat. `hnf10 convert` la reconoce por el
`model_index.json` de diffusers (`Flux2KleinPipeline`) y escribe tres componentes de pesos:

| id | tipo | componente | origen | tensores |
|---|---|---|---|---|
| 1 | 1 texto | `text.*`, codificador Qwen3 | `text_encoder/` | 1 + 11 por capa |
| 5 | 5 difusión | `dit.*`, el transformer de difusión | `transformer/` | 9 + 16 por bloque doble + 4 por simple |
| 6 | 6 autoencoder | `vae.*`, codificador y decodificador del VAE | `vae/` | los del checkpoint menos `bn.num_batches_tracked` |

más tokenizer (de `tokenizer/`, con `config.json` y `generation_config.json` del codificador),
configuración TNIH del codificador y plantilla. Los tres son obligatorios: un lector que no
conozca los tipos 5 y 6 rechaza el fichero, que es lo correcto (no es un modelo de chat).

- **Codificador**: el pipeline toma los estados ocultos tras las capas 9, 18 y 27 (`hidden_states[k]`
  de transformers, el embedding es el 0), así que se guardan las 27 primeras capas del Qwen3-4B y
  ni la norma final ni la cabeza. Normas Qwen3 normales (sin el `1 +` de Qwen3.5). TNIH con
  `num_hidden_layers` 27 y `final_norm` falso.
- **DiT**: nombres en `src/flux2.rs`. `ff_in` y `qkv_mlp` llevan la SwiGLU de mitades (puerta
  primero); `norm_out` da escala y luego desplazamiento. Capa = índice del bloque doble, o número
  de dobles + índice del simple.
- **VAE**: `vae.` + el nombre del checkpoint, con `to_out.0` → `to_out`; convoluciones
  `[salida, entrada, kh, kw]`; todo en FP16.

Propiedades de la configuración (componente 3), además de las marcas del chat de §10:

| clave | klein 4B | qué es |
|---|---|---|
| `image_family` | `flux2` | familia del generador |
| `text_hidden_layers`, `text_max_tokens`, `text_pad_token_id` | `9,18,27`, 512, 151643 | capas del codificador que se concatenan, tokens del prompt con relleno (del pipeline) y el token de relleno (`pad_token` del tokenizer), que también entra al DiT |
| `dit_double_layers`, `dit_single_layers` | 5, 20 | bloques |
| `dit_heads`, `dit_head_dim`, `dit_mlp_hidden` | 24, 128, 9216 | |
| `dit_in_channels`, `dit_context_dim`, `dit_time_channels` | 128, 7680, 256 | |
| `dit_rope_axes`, `dit_rope_theta`, `dit_norm_eps` | `32,32,32,32`, 2000, 1e-6 | RoPE de 4 ejes intercalado |
| `image_schedule` | `flux2` | sigmas de 1 a 1/n con el desplazamiento exponencial de `compute_empirical_mu`; Euler de flujo |
| `image_distilled`, `image_default_steps`, `image_train_timesteps` | sí, 4, 1000 | destilado: sin CFG |
| `vae_latent_channels`, `vae_block_channels`, `vae_layers_per_block`, `vae_norm_groups` | 32, `128,256,512,512`, 2, 32 | |
| `vae_batch_norm_eps`, `vae_patch`, `vae_scale`, `vae_mid_attention` | 1e-4, 2, 8, sí | normalización de los latentes, parcheo 2×2, factor de escala |

Escalones con `--escalones`: grupos `text` (codificador), `dit` (lineales de los bloques), `io`
(embedders, tiempo, modulaciones y salida) y `todo`. `x_embedder` (128 columnas), las normas y
el VAE van siempre en FP16. En FP16 el klein 4B ocupa 14,2 GB (6,2 de codificador, 7,75 de DiT,
0,17 de VAE) y se convierte en 79 s.


## 19. Qwen-Image-2.1 («hex-image»): generación de imagen (2026-12-06)

`hnf10 convert` la reconoce por el `model_index.json` de diffusers (`QwenImage21Pipeline`). Licencia
del modelo: Qwen Research License (uso no comercial); al redistribuir van la licencia, el aviso de
cambios y el NOTICE que pide. Componentes de pesos:

| id | tipo | componente | origen | tensores |
|---|---|---|---|---|
| 1 | 1 texto | `text.*`, el texto del Qwen3-VL 8B | `text_encoder/` | 1 + 11 por capa (las 36) |
| 5 | 5 difusión | `dit.*`, el transformer de difusión | `transformer/` | 9 + 9 por bloque |
| 6 | 6 autoencoder | `vae.*`, codificador y decodificador | `vae/` | todos los del checkpoint |
| 7 | 2 visión | `vision.*`, la torre del Qwen3-VL (opcional) | `text_encoder/` | 9 + 12 por capa + 6 por fusionador del deepstack |

más tokenizer y plantilla (de `processor/`) y la configuración TNIH del texto.

- **Codificador**: la salida que usa el pipeline es la de la última capa *antes* de la norma final,
  así que no se guardan ni la norma ni la cabeza. Mientras no haya imágenes, el RoPE 3D de Qwen3-VL
  es el 1D normal: TNIH de un Qwen3 denso con `final_norm` falso. El pipeline no usa la plantilla
  Jinja sino una en crudo con un system fijo, que va en propiedades.
- **Visión**: los nombres de la torre de Qwen3.5 (§17; `vision.patch_embed` aplanado a lineal
  `[1152, 1536]`) más `vision.deepstackN.{norm,fc1,fc2}`. Siempre en FP16 (1152 columnas no es
  múltiplo de 256).
- **DiT**: nombres en `src/qimage21.rs`: `dit.blockN.{q,k,v,o,q_norm,k_norm,mlp_gate,mlp_up,mlp_down}`,
  `dit.modulation` (escala 1, puerta 1, escala 2, puerta 2, compartida por los bloques),
  `dit.txt_norm` (peso centrado en cero: escala `w + 1`), `dit.txt_in`, `dit.txt_out`,
  `dit.img_in`, `dit.time.linear_{1,2}`, `dit.norm_out` (solo escala) y `dit.proj_out`.
- **VAE**: `vae.` + el nombre del checkpoint; convoluciones `[salida, entrada, kh, kw]`, normas RMS
  con su `gamma`; todo en FP16.

Propiedades de la configuración, las del Turbo:

| clave | valor | qué es |
|---|---|---|
| `image_family` | `qimage21` | familia del generador |
| `image_prompt_system`, `image_prompt_t2i`, `image_prompt_ti2i` | | el system (sus tokens se quitan de la salida del codificador) y las plantillas en crudo con `{}` donde va el prompt |
| `text_image_token_id`, `text_vision_start_id`, `text_vision_end_id`, `text_mrope_section` | 151655, 151652, 151653, `24,20,20` | lo de la visión del codificador |
| `dit_layers`, `dit_heads`, `dit_head_dim`, `dit_mlp_hidden` | 32, 32, 128, 12288 | |
| `dit_in_channels`, `dit_context_dim`, `dit_time_channels` | 64, 4096, 256 | |
| `dit_rope_axes`, `dit_rope_theta`, `dit_norm_eps` | `16,56,56`, 10000, 1e-6 | RoPE de 3 ejes (cuadro, alto, ancho) intercalado |
| `image_schedule`, `image_sample_sigmas`, `image_default_steps` | `qimage21`, 8 sigmas, 8 | sigmas fijos del pipeline; con el programador del checkpoint no se desplazan |
| `image_base_seq_len`, `image_max_seq_len`, `image_base_shift`, `image_max_shift` | 256, 8192, 0.5, 0.9 | el desplazamiento dinámico, por si otro checkpoint lo usa |
| `image_output_resolution`, `image_size_multiple` | 1024, 32 | |
| `vae_latent_channels`, `vae_base_dim`, `vae_decoder_base_dim`, `vae_dim_mult`, `vae_res_blocks` | 64, 96, 144, `1,2,4,8,8`, 2 | |
| `vae_temporal_downsample`, `vae_in_channels`, `vae_out_channels`, `vae_scale` | `0,1,1,1`, 4, 4, 16 | RGBA, ×16 |
| `vae_latents_mean`, `vae_latents_std` | 64 valores cada una | normalización de los latentes |
| `vision_*` | | la torre: capas, ancho, cabezas, parche, fusión, deepstack |

Escalones con `--escalones`: `text`, `dit`, `io` y `todo`, como §18. HQ8 (`todo=hq8`): 17,5 GB.
HQ44 (`todo=hq8,text=hq44,dit=hq44`): ver el README.

## 20. Gemma 4 12B («unified»): conversión y reparto de bits (2026-12-07)

`google/gemma-4-12B-it` (`model_type` `gemma4_unified`) entra por la conversión densa: es el mismo
decoder que el E2B y el E4B, sin PLE, con 48 capas (40 deslizantes y 8 globales, estas con K = V y
cabezas de 512) y un embebedor de imagen sin torre, que `--vision` escribe como componente con sus
propiedades (§10, 100 MB en FP16). El audio (una proyección) aún no se convierte. Las marcas del
chat salen de su `tokenizer_config.json` y de la plantilla (§10). La importancia de sus `mlp.down`
es la del v9.1, `data/hqs_v4/importance-down` (48 × 15.360).

| variante | receta | tamaño |
|---|---|---:|
| compacto | `--compacto --importance …`: atención y embedding HQ8, MLP HQ44 | 8,68 GB |
| atención en 4 bits | además `--attention hq44 --attention-v hq52 --embedding hq52 --mlp-down hq52` | 7,60 GB |

La segunda baja la atención: HQ44 en q, k, o, gate y up, y HQ52 en v y down. `--attention hq44` y
`--attention-v` son de este día. En Héctor, el compacto carga en 21 s con `--ctx auto` (13.312) en la 4070 Ti y va a
42 tok/s.

Acierto del token más probable con el prefijo correcto contra transformers (pesos bf16, cada capa
en fp32 mientras calcula), en las primeras 1.024 posiciones de `corpus_tecnico`, `corpus_narrativa`,
`ficha_qwen4.txt` y `codigo_encoding.txt` (estos dos, de los textos de calibración del Qwen3.5 9B),
3.550 posiciones con `<bos>`:

| variante | técnico | narrativa | ficha | código | total |
|---|---:|---:|---:|---:|---:|
| compacto | 72,5 % | 61,7 % | 84,0 % | 82,6 % | **75,8 %** |
| atención en 4 bits | 57,7 % | 53,7 % | 70,0 % | 76,0 % | 65,4 % |

McNemar, 552 posiciones que solo acierta el compacto frente a 183: p = 7,8e-44, y p < 1e-6 en cada
texto por separado. **Bajar la atención a 4 bits cuesta 10 puntos**, como en el E4B y el 26B (§16).

Los aciertos son más bajos que en el E4B por dos razones. El modelo «it» está muy indeciso con
texto suelto: la perplejidad de la propia referencia va de 217 a 726 según el texto. Y **las capas
globales del 12B amplifican cualquier error que les llegue**. Comparado el estado oculto tras cada
capa con transformers (64 tokens), el error del motor crece 1,27× en cada capa global y 1,01× en las
deslizantes. Con la atención en FP16 y con la MLP en HQ52 crece lo mismo, así que no viene de los
pesos de esas capas. Tampoco es del motor: transformers en fp32 con un 5 % de ruido metido a la
salida de la capa 0 da el mismo dibujo (1,32× en las globales, 1,14× en las deslizantes), y el E2B,
con la misma prueba, no lo tiene (1,02× en sus globales). Sus logits de atención no son mayores que
los del E2B (|q·k| máximo de 12-14 en las globales de los dos). Lo que sí cambia con los pesos es el
error de entrada: el de las primeras capas sale de la MLP en HQ44 y baja a la mitad con HQ52.

| variante | tamaño | técnico | narrativa | ficha | código | total |
|---|---:|---:|---:|---:|---:|---:|
| compacto (MLP HQ44) | 8,68 GB | 72,5 % | 61,7 % | 84,0 % | 82,6 % | 75,8 % |
| MLP HQ52 (`--compacto --mlp hq52`) | 9,73 GB | 77,1 % | 79,7 % | 82,7 % | 81,0 % | **80,5 %** |

La MLP en HQ52 gana al compacto con p = 2,1e-09 (470 posiciones contra 303), sobre todo en
narrativa, y empata o pierde un poco en ficha y código.

### Calibrado entero

Importancia de las 328 matrices con `scripts/importancia.py` sobre 8.192 tokens (fichas de Gemma
4 12B y Qwen3.5 y documentación de Hex-core, ajenos a los cuatro textos de evaluación; cada
documento empieza por `<bos>`). Queda en `/home/andres/Documentos/modelos/gemma-4-12B-calibracion/`.
El script devuelve ahora cada capa a sus pesos del fichero mapeado en vez de copiarla a bf16, y así
el 12B cabe en 22 GB de RAM.

| variante | receta (con `--compacto --importance`) | tamaño | técnico | narrativa | ficha | código | total |
|---|---|---:|---:|---:|---:|---:|---:|
| todo HQ44 | `--attention hq44 --embedding hq44` | 7,08 GB | 67,9 % | 62,6 % | 75,7 % | 80,7 % | 72,4 % |
| **todo HQ44, v en HQ52** | además `--attention-v hq52` | **7,12 GB** | **70,5 %** | **71,5 %** | **76,3 %** | **79,6 %** | **75,1 %** |

- Con `attn.v` en HQ52 (0,04 GB más) sube de 72,4 a 75,1 %, y en los cuatro textos.
- `v` es la matriz que más rinde por bit.
- En Héctor (4070 Ti) carga en 18 s con `--ctx auto` (96k de contexto) y va a 43-47 tok/s. El
  embedding en HQ44 lo lee el motor desde el 26B.
- Con `--vision`, 7,22 GB: los mismos tensores de texto y el embebedor de imagen. `--attention fp16` existe para estas
pruebas: sirve para ver cuánto pierde la atención cuantizada, no para distribuirse.

La referencia corre en 22 GB de RAM: los pesos de las capas se quedan en el safetensors mapeado y
cada capa pasa a fp32 solo mientras calcula (unos 2 minutos por 1.024 posiciones en 16 hilos).

## 21. Gemma 4 26B: expertos `down` en HQ52 por capa (2026-12-08)

El motor lee desde `2bdffba` (rama `gemma-expertos-hq52` de Hector-engine-v1.1) los expertos en
HQ52, cada matriz (`gate_up` o `down`) y cada capa por su lado: GM4X storage 5, layout 3, 184 bytes
por 256 columnas. `--experts-down-hq52 <capas>` (como `0,1,2,26-29`) pone en HQ52 el `down` de los
expertos de esas capas, con la misma importancia por experto que el HQ44; el resto sigue igual
(`--dense-hq8`, expertos HQ44). Cada capa así suma 35 MB.

Medido como el 12B (§20), contra transformers en 3.549 posiciones de los cuatro textos, con el
motor por `helios_runtime`:

| variante | texto | técnico | narrativa | ficha | código | total |
|---|---:|---:|---:|---:|---:|---:|
| `--dense-hq8` + importancia de expertos | 16,55 GB | 71,4 % | 73,2 % | 79,0 % | 85,0 % | 78,0 % |
| la misma + GPTQ (`hnf_refine`) | 16,55 GB | 72,1 % | 72,9 % | 83,7 % | 86,2 % | 79,7 % |
| **`down` HQ52 en 0, 1, 2, 5, 11, 17, 23 y 26-29** | **16,93 GB** | **72,3 %** | **74,5 %** | **82,5 %** | **87,4 %** | **80,2 %** |

- Con el `down` en HQ52 en 11 capas (las primeras, las últimas y una de cada pocas en medio) gana a
  la versión base con claridad (p = 8,2e-05).
- El GPTQ también suma frente a la base (p = 0,004), pero `hnf_refine` solo admite expertos HQ44:
  juntar los dos pide que el refinado se salte las matrices en HQ52.
- Con la visión (`add-vision`, 1,15 GB en FP16) el fichero ocupa 18,08 GB. Publicado en
  [hex-community/gemma4-26b-a4b-it-vision](https://huggingface.co/hex-community/gemma4-26b-a4b-it-vision)
  (2026-12-08).

## 22. Qwen-Image-2512 con Lightning: modulación en tablas y `hq31_g16` (2026-12-08)

`hnf10 convert --model Qwen-Image-2512/ --lora <Lightning.safetensors> --pasos 8` la reconoce por el
`model_index.json` de diffusers (`QwenImagePipeline`). Licencia Apache 2.0, igual que la LoRA
(`lightx2v/Qwen-Image-2512-Lightning`). Componentes de pesos:

| id | tipo | componente | origen | tensores |
|---|---|---|---|---|
| 1 | 1 texto | `text.*`, el texto del Qwen2.5-VL 7B | `text_encoder/` | 2 + 12 por capa (las 28) |
| 5 | 5 difusión | `dit.*`, el MMDiT con la LoRA fusionada | `transformer/` y la LoRA | 8 + 30 por bloque, 6 menos en el último |
| 6 | 6 autoencoder | `vae.*`, codificador y decodificador | `vae/` | todos los del checkpoint |

más tokenizer (`tokenizer/`: `vocab.json`, `merges.txt` y los tokens añadidos), plantilla y la
configuración TNIH del texto. La torre de visión del Qwen2.5-VL no va: generar desde texto no la usa.

- **Codificador**: un Qwen2 denso por el camino general (sesgo en q/k/v, sin norma de q/k). La
  tubería usa `hidden_states[-1]` de transformers, que es la salida *después* de la norma final, así
  que la norma va (`text.final_norm.weight`) y la cabeza no. El prompt va en una plantilla en crudo
  (propiedad `image_prompt_t2i`) y se quitan sus 34 primeros tokens (`image_prompt_drop`).
- **LoRA fusionada**: `W + alpha/rango · up·down` en las 12 lineales de cada bloque que toca (alpha 8,
  rango 64). No toca la modulación. Las de la salida de texto del último bloque no se usan.
- **Modulación en tablas**: `img_mod`, `txt_mod` y `norm_out.linear` solo dependen del paso de tiempo;
  con Lightning los pasos son fijos y no dependen del tamaño (desplazamiento exponencial con
  `base_shift = max_shift = log 3`). La conversión calcula su salida para cada paso como la tubería
  (el paso en BF16 dividido entre 1000, embebido sinusoidal de 256, lineales en BF16) y guarda:
  `dit.blockN.img.mod` y `dit.blockN.txt.mod` `[pasos, 6·3072]` (shift1, scale1, gate1, shift2,
  scale2, gate2) y `dit.norm_out.mod` `[pasos, 2·3072]` (scale, shift), en FP16. Son 6,8B parámetros
  menos (un tercio del DiT) a cambio de 35 MB. Tampoco va el embebido del tiempo.
- **DiT**, por corriente (`img` la imagen, `txt` el texto): `dit.blockN.{img,txt}.{q,k,v,o}` (peso y
  sesgo), `.{q_norm,k_norm}` (RMS), `.{mlp_up,mlp_down}` (peso y sesgo; GELU tanh entre medias).
  Fuera de los bloques: `dit.img_in`, `dit.txt_norm` (RMS), `dit.txt_in`, `dit.proj_out`. El último
  bloque no trae `txt.o` ni `txt.mlp_*`.
- **VAE**: `vae.` + el nombre del checkpoint, en FP16. Es el de Wan 2.1, con convoluciones causales 3D;
  para una imagen sola cada núcleo se queda en 2D, `[salida, entrada, kh, kw]`, con su última rebanada
  temporal (las anteriores caen sobre el relleno de ceros), y las `time_conv`, que diffusers se salta
  en el primer cuadro, no van.

Propiedades de la configuración:

| clave | valor | qué es |
|---|---|---|
| `image_family` | `qimage2512` | familia del generador |
| `image_prompt_t2i`, `image_prompt_drop`, `image_prompt_max_tokens` | plantilla, 34, 1024 | |
| `dit_layers`, `dit_heads`, `dit_head_dim`, `dit_mlp_hidden` | 60, 24, 128, 12288 | |
| `dit_in_channels`, `dit_out_channels`, `dit_patch`, `dit_context_dim` | 64, 16, 2, 3584 | |
| `dit_rope_axes`, `dit_rope_theta`, `dit_norm_eps` | `16,56,56`, 10000, 1e-6 | `QwenEmbedRope` con `scale_rope` |
| `image_schedule`, `image_sigmas`, `image_default_steps` | `lightning`, 8 sigmas, 8 | una fila de cada tabla por sigma, en orden; el último paso va a 0 |
| `image_output_resolution`, `image_size_multiple` | 1024, 16 | |
| `vae_latent_channels`, `vae_base_dim`, `vae_dim_mult`, `vae_res_blocks` | 16, 96, `1,2,4,4`, 2 | |
| `vae_temporal_downsample`, `vae_scale`, `vae_latents_mean`, `vae_latents_std` | `0,1,1`, 8, 16 valores cada una | |

**`hq31_g16`** (`src/hqs/g16.rs`): el HQ31 con grupos de 16 en vez de 8, 120 bytes por superbloque de
256 (3,75 bits): `d_scale`, `d_min`, `min_base` en FP16, 2 de relleno, escalas de grupo en 4 bits
(8 bytes), mínimos en 4 bits (8 bytes) y los 256 valores de 3 bits (3 bytes por cada 8). Peso =
q · (`d_scale` · s/15) / 7 + `min_base` + `d_min` · m/15. Cada grupo prueba todas las escalas útiles con
los mínimos posibles. Error L2 en el DiT: 11,2-14,6 % (HQ31: 10,3-12,4 %). Con grupos de 8 las imágenes no se ven
mejor.

Tokenizer: el checkpoint no trae `tokenizer.json` (transformers lo arma con `vocab.json` y
`merges.txt`), así que la conversión escribe uno con la parte de Qwen2 (BPE por bytes, la expresión de
pretokenizado de Qwen2 y NFC) y el vocabulario vacío para que el HTF tome el de `vocab.json`. Sin eso
el HTF partía el texto sin espacios. Comprobado con el tokenizer del motor: mismos ids que
transformers en las seis indicaciones de prueba, uno con emojis y kanji y otro con tabuladores y
saltos dobles.

Conversión con `--escalones todo=hq8,text=hq44,dit=hq31_g16` (16 min, 16 hilos): 10,68 GB, de ellos
6,39 GB el DiT, 4,2 GB el codificador y 90 MB el VAE; 717 matrices con la LoRA. `--bloques N` deja
solo los N primeros bloques del DiT (para pruebas: el último de ellos hace de último). La referencia
con volcados es `tools/qimage/qimage2512_ref.py` del motor (`--dit-bloques N` para el mismo recorte);
`cargo test -- --ignored tables_match` compara las tablas de un HNF con sus volcados: con 2 bloques, un
0,17-0,24 % de diferencia en todos los pasos, el redondeo de BF16 (las tablas siguen la tubería en
BF16 y la referencia calcula en FP32).

## 23. Inkling 2 Mini (2026-12-09)

`hnf10 convert --model Inkling-2-Mini/` lo reconoce por `model_type: inkling2_loop` en `config.json`.
Licencia Apache 2.0. Lee el checkpoint con sus nombres originales (`model.llm.*`); la referencia de
nombres es `conversion_mapping.py` de transformers (`inkling2`, `inkling2_text`, `inkling2_loop_text`).
El MTP (`mtp.safetensors`) queda fuera: el motor no lo usa.

Componentes: 1 texto, 2 tokenizer, 3 configuración, 4 plantilla, 5 visión (opcional, depende del 1). Los nombres canónicos están en la
tabla de `src/inkling2.rs`. Lo que no es de una GEMM grande va en FP16, salvo lo que el checkpoint
trae en FP32 (las consultas del residuo por bloques y de los mensajes, el sesgo del enrutador), que
se queda en FP32. `token_embedding` y `lm_head` van sin las filas de relleno del vocabulario.

Los expertos vienen en NVFP4 (dos E2M1 por byte, el par en el nibble bajo; una escala E4M3 por 16 y
un factor por experto `amax / outer_scale_denominator`) en 23 capas y en MXFP8 (E4M3 con una escala
E8M0 por 32) en las cuatro últimas (20-23). `w13` viene intercalado (fila par gate, impar up) y se
guarda con todas las gate y luego todas las up. Con `experts`:

- `original`: tal cual, sin recuantizar ni rellenar: cada fila, sus códigos y detrás sus escalas, como en
  el checkpoint. `nvfp4` son 18 B por cada 32 pesos (16 B de códigos E2M1 y dos escalas E4M3) y `mxfp8`
  33 B (32 B de códigos E4M3 y una escala E8M0); las filas, de un múltiplo de 32 columnas. El
  factor de cada experto NVFP4 va aparte en FP32: `layerN.moe.expert_factors.gate_up` y `.down`, `[E]`,
  fuera de `.moe.experts.` para que la caché de expertos del motor no lo tome por uno. El motor los
  descomprime con aritmética normal (código · escala es exacto en FP16), así que valen en todas las
  series RTX: los tensor cores FP4 no hacen falta. Con `mxfp8_gate_up=hq52`, el `gate_up` de las capas
  en MXFP8 se recuantiza a HQ52 y su `down` sigue tal cual.
- `hq44` o `fp16`: descuantizados a FP32 y recuantizados; en HQ44, `down` lleva columnas de ceros hasta un
  múltiplo de 256 (`logical_last` dice las de verdad). HQ44 se aparta un 5,9 % de cada experto, y se
  nota en la fidelidad: KL 0,0098 con el texto forzado, frente a 0,0051 con `original`.

**Visión** (`src/inkling2_vision.rs`): la torre (`model.visual.*`, BF16) va en FP16 en el componente 5.
q, k y v de cada capa se juntan en `vision.layerN.attn.qkv` (`[3·1024, 1024]`, en ese orden); la tabla de
nombres está en el fichero. Propiedades: `vision_family = inkling2`, `vision_depth`, `vision_hidden`,
`vision_heads`, `vision_intermediate`, `vision_patch` (20), `vision_merge` (2), `vision_grid` (32, la
rejilla de la posición aprendida), `vision_projection`, `vision_out_hidden`, `vision_norm_eps`,
`vision_rope_theta` y los tokens de la imagen: `image_token_id` (el marcador, uno por cada 2×2
parches), `image_start_token_id` (`<|content_image|>`) e `image_end_token_id` (`<|end_message|>`).

**Marcas del chat:** no se escriben. El turno de Inkling (`<|message_user|><|content_text|>…<|end_message|>`,
un token por rol y otro por tipo de contenido, el razonamiento en su propio mensaje y el esfuerzo en un
`system`) no cabe en el esquema `chat_*` de ChatML; la plantilla, que va entera, es la que lo define.

Propiedades: `text_family = inkling2`, `layer_types` (`s` local, `g` global), `loop_start`, `loop_end`,
`loop_passes`, `loop_gate_rank`, `attn_res_block`, `sliding_window`, `rel_extent`, `rel_dim`,
`sconv_kernel`, `log_scaling_floor`, `log_scaling_alpha`, `qk_clip`, `rel_clip`, `mlp_gate_softcap`,
`mlp_up_softcap`, `final_logit_softcapping`, `moe_route_scale`, `moe_experts`, `moe_top_k`,
`moe_intermediate`.

El tokenizer trocea con una regex de tipo o200k (la de GPT-4o: números de 1 a 3 cifras, mayúsculas y
minúsculas por separado y las marcas `\p{M}` dentro de la palabra) y sin normalizador. El HTF lo dice
con `pre_tokenizer_type` 2, que se pone cuando el `pre_tokenizer` de `tokenizer.json` trae esa regex;
el motor la tiene escrita aparte de la de Qwen y no aplica NFC con ella.

## 24. MiniCPM5 MoE (2026-12-10)

`hnf10 convert --model MiniCPM5-15B-A2.5B/` lo reconoce por `model_type: minicpm5_moe` en `config.json`.
Licencia Apache 2.0. Solo texto: openbmb no publica visión sobre este modelo. La referencia es
`models/minicpm5_moe` de transformers; su `conversion_mapping.py` renombra `q_proj` a `q_gate_proj` y
junta los expertos como en qwen2_moe.

Componentes: 1 texto, 2 tokenizer, 3 configuración, 4 plantilla. El motor lo lleva por el camino
general (`arch: qwen2`), con todas las capas de atención. Es un transformer de los de siempre con tres
piezas que el motor ya conoce de otros modelos:

- **Atención con puerta de salida**, como la de Qwen3.5: `q_proj` tiene `2·H·D` filas y, por cabeza,
  la consulta y luego la puerta. No lleva normas de q ni de k. RoPE entero, `rope_theta` 5e6.
- **MoE con experto compartido**, como el de Qwen, pero el compartido entra sin puerta y es más estrecho
  (512) que la MLP densa de las primeras `first_k_dense_replace` capas (8192), que no llevan MoE.
- **Enrutador sigmoide**, el de Inkling 2: σ(logit) + `e_score_correction_bias` elige los k expertos; sus
  pesos son las σ elegidas, normalizadas y por `routed_scaling_factor` (3,66). El sesgo va en FP32. Se
  para si el checkpoint pide enrutado por grupos (`n_group` > 1), que el motor no hace.

| checkpoint (`model.`) | canónico | |
|---|---|---|
| `layers.N.input_layernorm`, `post_attention_layernorm` | `layerN.ln_attn_in`, `ln_attn_out` | RMSNorm con el peso tal cual |
| `self_attn.q_proj` (o `q_gate_proj`), `k_proj`, `v_proj`, `o_proj` | `attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | |
| `mlp.gate_proj`… (densas), `mlp.shared_experts.*_proj` | `mlp.gate`, `mlp.up`, `mlp.down` | |
| `mlp.gate.weight`, `mlp.gate.e_score_correction_bias` | `moe.router.weight`, `moe.router.bias` (FP32) | |
| `mlp.experts.E.gate_proj`, `up_proj` | `moe.experts.gate_up.weight` `[E, 2I, ancho]` | por experto, gate y luego up |
| `mlp.experts.E.down_proj` | `moe.experts.down.weight` `[E, ancho, I]` | |

Los expertos vienen sueltos (`mlp.experts.E.gate_proj.weight`…) y se juntan por filas al escribir; también
se aceptan ya juntos (`experts.gate_up_proj`, como guarda transformers). Cada trozo son filas enteras, así
que cuantizarlo por separado da lo mismo que el tensor entero.

**Escalones** por grupos, como Qwen3.5 (§17): `emb`, `head`, `attn`, `mlp` (la MLP densa y el compartido),
`mlp_down`, `experts` (`fp16`, `hq44` o, desde el 2026-12-12, `hq31_g16`) y `todo`; `--experts-down-hq52` sube el `down` de los expertos de las
capas que se digan. **Importancia**: con `--importance`, cada matriz que va en HQ44, HQ52 o `hq31_g16` lleva
la suya, `<dir>/<nombre en el checkpoint>.f32`; la de los expertos va por experto con los nombres de
transformers, `model.layers.N.mlp.experts.gate_up_proj.f32` `[E, ancho]` y `…down_proj.f32` `[E, I]`. La
escribe `tools/minicpm5/minicpm5_importancia.py` del motor.

**Expertos en 3 bits** (2026-12-12): `--escalones todo=hq44,attn=hq52,head=hq52,experts=hq31_g16` con la importancia
de siempre da 7,35 GB (13 min), lo bastante para que el modelo quepa entero en una tarjeta de 8 GB. Con el texto
forzado frente a transformers en FP32 elige el mismo token en el 85,2 % (técnico) y el 83,1 % (narrativa), KL
0,119 y 0,149: 6 puntos menos que la receta en HQ44 (91,0/89,3 %, KL 0,058/0,071). En tareas no se nota: HumanEval
93,9 % sin razonar y 95,7 % razonando (HQ44: 92,7 y 96,3 %) y el mismo resultado en el banco de herramientas del motor. Lo lee el motor desde
el commit que añade `launch_gemv_hq31_g16_indexed`.

**Marcas del chat**: ChatML con las de Qwen3.5 (`chat_turn_open`…, `<think>\n` y `<think>\n\n</think>\n\n`), y
`chat_begin = <s>`: la plantilla empieza la conversación con `bos_token`, y el motor lo escribe en su formato
propio antes del primer turno. Se comprueba que la plantilla empiece así.

Propiedades: `layer_types` (todo `a`), `attn_output_gate`, `moe_experts`, `moe_top_k`, `moe_intermediate`,
`moe_router = sigmoid`, `moe_route_scale` y las marcas del chat.

**Tokenizer**: su `pre_tokenizer` aparta primero los números en grupos de hasta tres cifras (`Split` de
`\p{N}{1,3}`, Isolated) y luego aplica una regex de tipo GPT con `\p{N}+`, sin normalizador. Va con
`pre_tokenizer_type` 3 (`digits3_split` en `src/htf/binary.rs`). Los primeros HNF del 2026-12-10 caían en
el de Qwen (0), que parte los números cifra a cifra: decodificaban igual, pero el modelo recibía los
números troceados como nunca los vio y en HumanEval leía «fib(8) → 2» donde el enunciado ponía 21. Se
reconvirtieron; con el tipo 3, los ids son los de transformers en los 170 textos probados.

## 25. Recuantizar un HNF ya convertido: los mezcladores del Qwen4 (2026-12-22)

`hnf10 requantize --from A --to B --escalones mixers=hq8` copia un HNF y pasa a HQ8 las matrices de texto que
lleva en FP16 y a las que esos escalones dan HQ8. No necesita el checkpoint. Lo ya cuantizado se copia byte a
byte, comprobando su hash al leerlo, así que un modelo refinado conserva su refinado. Los tensores se vuelven a
colocar, las propiedades y los recursos no cambian, y la procedencia gana un paso `recuantizar` con los tensores
tocados. Escribe en `B.part` y solo lo renombra al terminar.

El grupo `mixers` es el `down` y el `up` de los mezcladores de las hyper-connections del Qwen4
(`hc_attn`, `hc_mlp` y `hc_out`): 162 matrices en el 35B, 680 MB en FP16 que se leen enteros en cada token. `todo`
no lo toca. `norm` e `inject` siguen en FP16.

Medido con el Qwen4 35B-A3B hq3, 318 MB menos (32,76 GB), con el motor 2026.12.21.1, que ya lo lee:

| | mezcladores en FP16 | en HQ8 |
|---|---|---|
| RTX 4070 Ti (tok/s) | 80,6 | 87,1 |
| RTX 2080 Ti | 58,7 | 63,4 |
| las dos | 93,9 | 101,1 |
| KL frente a la referencia FP32 | 0,0485 | 0,0502 |
| mismo token que la referencia | 91,9 % | 92,2 % |

Velocidad: ventana de 4.096, ocho preguntas de 200 tokens, media de dos rondas. Fidelidad: 2.044 puestos de texto
forzado; las diferencias están dentro del ruido.

## 26. El muestreo del fabricante (2026-12-23)

Cómo quiere el fabricante que se elija cada token va en propiedades de la configuración, todas opcionales:

| clave | tipo | qué es |
|---|---|---|
| `sampling_temperature` | real | temperatura |
| `sampling_top_k` | entero | solo entre los K más probables |
| `sampling_top_p` | real | de esos, los que suman esa probabilidad |
| `sampling_min_p` | real | fuera los que no lleguen a esa parte del más probable |
| `sampling_presence_penalty` | real | resta fija a lo ya escrito |
| `sampling_repetition_penalty` | real | más de 1 frena lo ya escrito |

Con el prefijo `sampling_no_thinking_` van las de los turnos **sin razonamiento**, cuando la ficha del modelo pide
otras; la que falte ahí es la general. Una clave que falta quiere decir que el fabricante no la da: el motor pone la
suya. Un motor anterior a estas claves abre el fichero y no las mira.

`convert` toma las generales del `generation_config.json` del checkpoint en todas las familias de texto. No todas
salen de ahí: el Qwen3.5 9B no trae ese fichero, y las de sin razonar solo están en la ficha de cada modelo. Para eso,
y para los HNF ya convertidos:

```
hnf10 sampling modelo.hnf --model <checkpoint> --no-thinking temperature=0.7,top_p=0.8,top_k=20
hnf10 sampling modelo.hnf --general temperature=1.0,top_p=0.95,top_k=20
```

Trabaja en el propio fichero: añade los metadatos al final y cambia de cabecera (§2), sin copiar ni leer los pesos, y
deja un paso de procedencia. El SHA-256 del fichero y su tamaño cambian; los tensores, no.

## 27. Wan 2.2 A14B: vídeo en 4 pasos, desde texto o desde una foto y texto (2026-12-25)

`hnf10 convert --model Wan2.2-T2V-A14B/ --lora <carpeta>` lo reconoce por el `model_index.json` de
diffusers (`WanPipeline`, o `WanImageToVideoPipeline` para el I2V-A14B, que parte de una foto) y pide los dos DiT: el 5B
no se convierte. `--lora`
es una carpeta con las dos LoRA de 4 pasos de lightx2v (una con `high_noise` en el nombre y otra con
`low_noise`); sin ella se busca `lora-4pasos/` dentro del checkpoint. Componentes de pesos:

| id | tipo | componente | origen | tensores |
|---|---|---|---|---|
| 1 | 1 texto | `text.*`, el codificador UMT5-XXL | `text_encoder/` | 2 + 10 por capa (las 24) |
| 5 | 5 difusión | `dit_high.*` y `dit_low.*`, cada uno con su LoRA fusionada | `transformer/`, `transformer_2/` y las LoRA | 9 + 27 por bloque, cada uno |
| 6 | 6 autoencoder | `vae.*`, solo el decodificador; en I2V, entero | `vae/` | los de `decoder.` y `post_quant_conv`; en I2V, además `encoder.` y `quant_conv` |

más tokenizer y la configuración TNIH del texto.

- **Los dos DiT** («MoE» por pasos, no por tokens): `dit_high` hace los pasos de mucho ruido y `dit_low`
  los de poco. Van uno detrás de otro y cada uno por bloques, para leerlos y soltarlos por separado.
- **LoRA fusionada**: `W + up·down` (por alpha/rango, si lo traen) en las diez lineales de cada bloque. Las de I2V
  (lightx2v, 1022) tocan también las lineales de fuera y suman diferencias sueltas a normas, sesgos y tablas (`.diff`, `.diff_b`,
  `.diff_m`): van todas. Lo único que se deja son las ramas de imagen de Wan 2.1 (`_img`, `img_emb`), que estos DiT no
  tienen; si sobra cualquier otro tensor, la conversión falla.
- **I2V**: `patch_in` pasa de 64 a 144 columnas, porque el DiT recibe 36 canales: 16 de ruido, 4 de máscara (1 en el primer
  cuadro latente, 0 en los demás) y 16 con los latentes, normalizados, de un vídeo con la foto en el primer cuadro y ceros
  (gris) detrás. No hay codificador de imagen aparte. El motor lo sabe porque `dit_in_channels` es mayor que `dit_out_channels`.
- **Modulación en tablas**, como en el §22: los pasos son fijos (1, 3/4, 1/2 y 1/4 con desplazamiento 5) y
  cada DiT solo ve los suyos. `dit_X.blockN.mod` `[2, 6·5120]` (shift, scale y gate de la atención; shift,
  scale y gate de la MLP) y `dit_X.norm_out.mod` `[2, 2·5120]` (scale, shift), en FP16. El embebido del
  tiempo no va.
- **DiT**, por bloque: `self.{q,k,v,o}` y `cross.{q,k,v,o}` (peso y sesgo), sus `{q_norm,k_norm}` (RMS sobre
  todas las cabezas), `cross_norm` (LayerNorm con peso y sesgo) y `{mlp_up,mlp_down}` (GELU tanh). Fuera:
  `patch_in` (los parches de 1×2×2 como lineal de 64 columnas), `text_in1`, `text_in2` y `proj_out`.
- **Codificador**: `text.layerN.attn.{q,k,v,o}_proj`, `attn.rel_bias` (32 cubos por cabeza, cada capa el
  suyo), `mlp.{gate,up,down}` (`down(gelu(gate) · up)`) y dos normas RMS. TNIH no tiene campos para el sesgo
  relativo: va en `umt5_*`.
- **VAE**: el de Wan 2.1. Los núcleos causales 3D `[salida, entrada, t, kh, kw]` se guardan
  `[salida, t·entrada, kh, kw]`, con el tiempo por fuera de los canales: el motor los calcula como una
  convolución 2D sobre los cuadros apilados, del más antiguo al actual.
- **Tokenizer** Unigram: el HTF guarda la puntuación de cada pieza.

Propiedades de la configuración:

| clave | valor | qué es |
|---|---|---|
| `video_family` | `wan22` | familia del generador |
| `video_prompt_max_tokens` | 512 | |
| `video_fps`, `video_default_frames` | 16, 81 | los cuadros son 4n + 1 |
| `video_default_width`, `video_default_height`, `video_size_multiple` | 832, 480, 16 | |
| `video_sigmas` | 1, 0,9375, 0,8333, 0,625 | un paso por sigma; el último va a 0 |
| `video_experts`, `video_steps_per_expert` | `dit_high,dit_low`, 2 | quién hace cada paso; una fila de sus tablas por paso |
| `umt5_relative_buckets`, `umt5_relative_max_distance` | 32, 128 | |
| `dit_layers`, `dit_heads`, `dit_head_dim`, `dit_mlp_hidden` | 40, 40, 128, 13824 | |
| `dit_in_channels`, `dit_out_channels`, `dit_patch`, `dit_context_dim` | 16 (36 en I2V), 16, 2, 4096 | sin `dit_out_channels`, los mismos que entran |
| `dit_rope_axes`, `dit_rope_theta`, `dit_norm_eps` | `44,42,42` (tiempo, alto, ancho), 10000, 1e-6 | |
| `vae_latent_channels`, `vae_base_dim`, `vae_dim_mult`, `vae_res_blocks` | 16, 96, `1,2,4,4`, 2 | |
| `vae_temporal_downsample`, `vae_scale`, `vae_scale_temporal` | `0,1,1`, 8, 4 | |
| `vae_latents_mean`, `vae_latents_std` | 16 valores cada una | |

Escalones: grupos `text`, `high`, `low`, `dit` (los dos), `io` y `todo`, con `fp16`, `hq8`, `hq52`, `hq44` o
`hq31_g16`. Dentro de los DiT, una regla da su escalón a un tipo de matriz en todos los bloques o en un tramo:
`high.self.v.0-4=hq52`, `low.mlp_down=hq8`, `dit.self.q.0-14=hq52` (los dos DiT); manda la última que toca.
`patch_in`, el sesgo relativo, las normas, las tablas y el VAE van siempre en FP16. `--bloques N` deja los N
primeros bloques de cada DiT, para pruebas. `--importance <carpeta>` calibra las matrices de los DiT que van en
HQ44, HQ52 o HQ31 con un `<nombre canónico>.f32` por matriz (media de x² por columna de entrada), que escribe
`tools/wan22/wan22_sensibilidad.py` del motor.

**Dónde está el error de los DiT.** Esa herramienta cambia en la referencia (FP32, 320×192×17, dos textos) un
tipo de matriz en un tramo de bloques por su versión HQ44 y mira cuánto se aparta la velocidad del paso. Los 15
primeros bloques de cada DiT ponen el 92 % del error al cuadrado en `dit_high` y el 97 % en `dit_low`; del 20 en
adelante, el 4 y el 1 %. Por tipos, lo que más pesa son `self.o`, `self.v` y la MLP, y en `dit_low` también `self.k` y `cross.q`.
De ahí las recetas (todas con el codificador y `io` en HQ8; velocidad de cada paso frente a diffusers en BF16 con la
entrada forzada, 832×480; «mercado» no estaba en la calibración):

| Receta de los DiT | Tamaño | mercado, 33 cuadros | costa, 33 | zorro, 81 |
|---|---|---|---|---|
| `dit=hq44`, sin importancia | 23,0 GB | 21/33/19/12 % | 18/23/12/10 % | 10/18/12/9 % |
| bloques 0-14 en HQ52, importancia | 24,3 GB | 15/24/15/10 % | 10/17/10/9 % | 8/13/10/7 % |
| por matriz y tramo, con `low` 20-39 en HQ31, importancia | 24,8 GB | 13/22/14/11 % | 12/14/11/10 % | 9/12/11/9 % |
| 0-9 en HQ8 y 10-19 en HQ52, importancia | 27,2 GB | 12/23/12/8 % | 8/14/9/8 % | 8/11/8/6 % |
| **por matriz y tramo**, importancia | 27,2 GB | 11/22/12/8 % | 10/12/8/8 % | 8/12/8/6 % |

La recomendada es la última, en `recetas/wan22-t2v-a14b.txt`: cada matriz y tramo de cinco bloques lleva HQ8, HQ52 o
HQ44 según cuánto error quita por byte. Queda igualada con la de 0-9 en HQ8. Para equipos con menos RAM, la de 0-14 en
HQ52. El HQ31 en los últimos bloques no compensa: estropea los dos pasos finales, los del detalle.

Lo que queda es cuantización: con los pesos de la de 0-9 en HQ8, la referencia en FP32 se
aparta un 8,2/9,2/8,7/8,1 % (zorro pequeño) y el motor, un 8,4/10,2/8,9/8,2 %.

La conversión tarda unos 20 min con 16 hilos. El codificador en
HQ44 ahorra 2,7 GB pero se nota: su salida se aparta un 16-35 % según el prompt (en HQ8, un 1,2-1,5 %) y el
vídeo cambia de escena. Frente a diffusers con el mismo ruido, un plano de costa de 33 cuadros da 13,5 dB
con el texto exacto, 13,7 con el codificador en HQ8 y 10,3 en HQ44. Con dos bloques en FP16 (`--bloques 2`)
el DiT del motor se aparta un 0,06-0,11 % por bloque.

**I2V.** Con la misma receta y su propia importancia (cuatro fotos, 33 cuadros), 27,3 GB. Velocidad de cada paso frente a
diffusers con la entrada forzada: 3,3/1,5/2,0/1,7 % (320×192×17, FP32) y 3,6/2,0/2,5/2,5 % y 6,6/2,9/3,1/3,0 % (480×832×33, BF16). La
receta no se ha buscado de nuevo para este modelo.

**Con poco disco.** Los dos DiT ocupan 114 GB en FP32. Si existe `transformer_2/PENDIENTE`, el conversor escribe todo
lo anterior a `dit_low` y espera a que ese fichero desaparezca: da tiempo a soltar `transformer/` y bajar el otro. La
cabecera de `transformer_2`, lo que no son matrices de los bloques y el embebido del tiempo tienen que estar desde el principio.

La referencia con volcados es `tools/wan22/wan22_ref.py` del motor;
`WAN22=<checkpoint> WAN22_REF=<carpeta> cargo test --release -- --ignored wan22` compara con ella las tablas
de modulación.

## 28. LoRA de la cabeza dentro del HNF (2026-12-29)

Un HNF de texto ya convertido puede llevar una LoRA que solo toque la cabeza, la matriz que da la puntuación de
cada palabra. Sirve para corregir qué palabra se elige sin tocar lo que calculan las capas; nace para el Qwen4
35B, que a veces mete una palabra en chino en mitad de una frase en otro idioma.

```
hnf10 add-lora modelo.hnf <carpeta PEFT>
hnf10 remove-lora modelo.hnf
```

Con eso basta: el fichero declara que la lleva y el motor la carga solo. Se llama como la carpeta; `--name` pone otro
nombre y `--source` apunta en la procedencia de dónde sale y con qué licencia. Para probar una sin guardarla,
el motor la suma en marcha con `--lora <carpeta PEFT>`.

- **Componente:** tipo 19, opcional y sin tensores en el índice, como la plantilla. Es a propósito: un motor anterior
  rechaza un fichero con tensores de un tipo que no conoce, pero pasa por alto un recurso opcional, así que abre
  el modelo y funciona sin la LoRA. Uno por fichero.
- **Payload:** un safetensors con `lm_head.lora_down` [rango, ancho] y `lm_head.lora_up` [vocabulario, rango], en
  FP16, esta ya multiplicada por la escala (`alpha / r`, o `alpha / √r` con rsLoRA). El motor hace
  `logits += lora_up · (lora_down · x)`, con x la entrada de la cabeza.
- **En el sitio:** el payload y los metadatos nuevos van detrás de lo que hay y después se cambia de cabecera (§2), sin
  copiar el modelo ni leer sus pesos. Si se corta, sigue mandando lo de antes. Poner otra sustituye a la anterior, cuyos
  bytes se quedan en el fichero sin usar. Tras `remove-lora` la identidad vuelve a ser la de antes.
- **Se rechaza** la que toca cualquier otra matriz, la que no cuadra con la cabeza y la que usa algo que aquí no se
  aplica (DoRA, `modules_to_save`, sesgos, rangos por matriz).

Va aparte y no fundida en la cabeza porque la del Qwen4 está en HQ44: fundirla pediría la matriz original y volver a
cuantizar, y no se podría apagar.

## 29. Muse Glimmer 1.5 30B INT4 (2026-12-31)

```
hnf10 convert --model Muse-Glimmer-1.5-30B-INT4/ --out muse-glimmer-1.5-30b-int4-vision.v10.hnf
```

Se reconoce por `model_type: muse_glimmer` y solo admite el repositorio INT4 oficial. El modelo se entrenó para esa
rejilla de 4 bits, así que **no se recuantiza nada**: se copian los códigos, las escalas y los desplazamientos, y no hay
opciones de formato. El borrador es otro repositorio (`-assistant`): se busca en `assistant/` dentro del checkpoint, o donde diga
`--borrador`; sin él, el HNF va sin acelerador. Código en `src/glimmer.rs` y `src/glimmer_parts.rs`.

| componente | tipo | tensores | tamaño |
|---|---|---|---|
| 1 texto (52 capas) | 1 | 627 | 14,37 GB |
| 5 visión (50 capas) | 2, opcional | 809 | 1,66 GB |
| 6 borrador DFlash-2 (5 capas) | 7, opcional | 81 | 1,75 GB |

Formatos:

| dtype | dónde | disposición |
|---|---|---|
| `fq4_g256` | las matrices del texto (embebido y cabeza incluidos) y las del borrador | 132 B por 256 pesos, en dos planos: primero todos los códigos del tensor, `[N, K/2]`; detrás, por fila y grupo de 256, {escala, desplazamiento} FP16. Peso = (código + desplazamiento) · escala |
| `q4a_b32` | visión: `q`, `k`, `proj`, `fc1` | bloques de 20 B por 32 pesos: escala y mínimo FP16 y 16 B de códigos. Peso = código · escala + mínimo |
| `q8_b32` | visión: `v`, `fc2` | el de siempre: escala FP16 y 32 códigos i8 |
| `fp16` | lo que viene en BF16: normas, sesgos, proyector, convoluciones y selector | |

En los de 4 bits el nibble bajo es la columna par. Las filas de q y k van en el orden `rotate_half`. El fabricante redondea
además cada peso a BF16. Al pasar a FP16, 28.456 valores muy pequeños no caben exactos; el que más se mueve, 3e-8.

Propiedades, en la configuración:

- **Texto:** `text_family = muse_glimmer`, `layer_types` (`s` ventana de `sliding_window`, `g` completa), `rope_global_layers = false`
  (las completas no llevan posición), `attn_gate = output_sigmoid` (σ(gate·x) multiplica la salida antes de `o_proj`), `qk_norm =
  rms_unscaled` y `q_scale`, `layer_norm_weight_offset = 1` (las cuatro normas de la capa multiplican por 1 + peso; la final, por
  el peso), `post_norm_eps`, `embed_norm` (RMSNorm sin pesos tras el embebido; el borrador lo usa sin ella), `output_multiplier`,
  `final_logit_softcapping`, `stop_token_ids`.
- **Con qué se entrenó** (`qat_quantization_spec.json`): `kv_quant = fq4`, `kv_quant_group = 32`, `kv_quant_layers = g`: K (tras su norma) y V de
  las capas completas en 4 bits, por token y cabeza, con la rejilla de los pesos y grupos de 32; las de ventana, sin
  cuantizar. `activation_quant = int8_symmetric_per_token`: las entradas de las matrices del texto, salvo el embebido. El fabricante
  admite dejar las activaciones en FP16.
- **Turno:** `channel_*`. Un mensaje es `<|start|>rol[ to=destinatario]<|message|>…`, cerrado con `<|eom|>` (el turno sigue) o `<|eot|>` (acaba).
  Destinatarios: `self` (razonamiento), `commentary`, `user`. No se escriben `chat_*`, que describen un turno ChatML.
- **Agente:** `reasoning_efforts` (nombre=valor, de la plantilla), `reasoning_effort_default = xhigh`, `agent_reasoning_effort = high` (el
  fabricante recomienda `high` o `xhigh` para agentes; elegir `high` es de esta conversión), `tool_syntax = atem_xml`, `tool_calls_open`,
  `tool_calls_close` y `tool_calls_per_message = 1`. El muestreo, en `sampling_*` (§26): 1,0, top-k 64, top-p 0,95.
- **Visión:** `vision_family = muse_glimmer` y `vision_*` (`vision_layer_types`: `w` ventana de `vision_grid` parches de lado, `g` completa), más los ids
  de imagen y vídeo.
- **Borrador**, como propiedades de su componente: `draft_family = dflash2` y `draft_*`. `draft_block` incluye el último token
  aceptado. Usa el embebido y la cabeza del texto, sin `output_multiplier` ni límite de logits.

`ignore_merges` del tokenizer no se guarda: las fusiones alcanzan los 200.000 tokens del vocabulario y no cambia ningún id.

**Comprobado:** los 754 pesos cuantizados, reconstruidos desde el HNF con un lector aparte, son iguales bit a bit a los de la
fórmula publicada; los 2.925 tensores de los dos repositorios se usan; la plantilla es igual byte a byte; el
tokenizer del HNF da los mismos ids que `tokenizers` en 547 textos (371.762 ids). **Sin comprobar:** ningún motor lo ha
ejecutado todavía. Hace falta uno que conozca el componente 7, `fq4_g256` y `q4a_b32`.
