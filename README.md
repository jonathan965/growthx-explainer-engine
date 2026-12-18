# GROWTHx Explainer Engine (`v1.0`)

Versión congelada y reutilizable del motor 2D explicativo (`1920x1080`, `24 fps`) de **GROWTHx**, diseñada para **resúmenes de libros**, **diagramas psicológicos** o **insertos visuales puntuales** dentro de videos largos.

## Qué incluye
- **`scripts/render_long.py`** — Motor 2D con 6 bloques reutilizables sincronizados con `audio/words.json` (`"start": "say:..."`):
  1. `character_headline` — Personaje a izquierda/derecha + etiqueta + titular con palabra resaltada.
  2. `comparison` — Tarjetas `A vs B` con badge `VS` y viñetas secuenciales.
  3. `diagram` — Diagramas paso a paso (3–4 cajas + flechas + tarjeta de conclusión).
  4. `chapter_card` — Aperturas numeradas de capítulo (`01`, `02`, ...).
  5. `story_stat` — Foto HD con Ken Burns + número/dato gigante + personaje reaccionando en esquina.
  6. `cta_comment` — Tarjeta final optimizada para disparar comentarios.
- **`scripts/gen_sfx.py`** — SFX procedurales ligeros (`pop.wav`, `whoosh.wav`, `thud.wav`).
- **`scripts/generate_voice_long.py`** — `Qwen3-TTS` por párrafos + `faster-whisper` seguro para Python 3.13 (`soundfile` NumPy float32).
- **`notebooks/GROWTHx_Long_Studio_Colab.ipynb`** — Notebook de 1 clic para Google Colab (Tesla T4).
- **`assets/character/`** — Poses base recortadas en PNG transparente (`explaining.png`, `thinking.png`, `shocked.png`).
- **`episodes/demo_hook/episode.json`** — Ejemplo completo de 30 s con los 6 bloques.

## Uso rápido
```bash
python3 scripts/gen_sfx.py
python3 scripts/render_long.py episodes/demo_hook/episode.json out/demo.mp4 --stills
python3 scripts/render_long.py episodes/demo_hook/episode.json out/demo.mp4
```
