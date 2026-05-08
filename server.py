import io
import torch
import uvicorn
import httpx
import soundfile as sf
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from fastapi.responses import Response, JSONResponse
from omnivoice import OmniVoice
from faster_whisper import WhisperModel

app = FastAPI(title="OmniVoice TTS + STT API")

# ── Pastas ────────────────────────────────────────────────────────────────────
CACHE_DIR = Path("cache_audios")
CACHE_DIR.mkdir(exist_ok=True)

# ── Mapeamento PT → EN ────────────────────────────────────────────────────────
TRADUCOES_PT_EN = {
    "sotaque americano": "american accent",
    "sotaque australiano": "australian accent",
    "sotaque britânico": "british accent",
    "sotaque canadense": "canadian accent",
    "sotaque português": "portuguese accent",
    "sotaque chinês": "chinese accent",
    "sotaque indiano": "indian accent",
    "sotaque japonês": "japanese accent",
    "sotaque coreano": "korean accent",
    "sotaque russo": "russian accent",
    "criança": "child",
    "adolescente": "teenager",
    "jovem adulto": "young adult",
    "meia-idade": "middle-aged",
    "idoso": "elderly",
    "feminino": "female",
    "masculino": "male",
    "tom agudo": "high pitch",
    "tom muito agudo": "very high pitch",
    "tom grave": "low pitch",
    "tom muito grave": "very low pitch",
    "tom moderado": "moderate pitch",
    "sussurro": "whisper",
}

VALID_INSTRUCTS = list(TRADUCOES_PT_EN.values())

# ── Dispositivo ───────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

# ── Modelos ───────────────────────────────────────────────────────────────────
print("⏳ Carregando OmniVoice...")
tts_model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map=f"{device}:0" if device == "cuda" else device,
    dtype=torch.float16 if device == "cuda" else torch.float32,
)

print("⏳ Carregando Whisper large-v3...")
# large-v3 → melhor qualidade; troque por "medium" ou "small" se quiser menos VRAM
whisper_model = WhisperModel("large-v3", device=device, compute_type=compute_type)
print("✅ Modelos prontos!")

# ── Schemas ───────────────────────────────────────────────────────────────────
class TTSRequest(BaseModel):
    text: str
    ref_audio_url: Optional[str] = None
    ref_text: Optional[str] = ""
    instruct: str = "female, portuguese accent"
    guidance: float = 3.0
    steps: int = 32
    speed: float = 1.0
    duration: Optional[float] = None

# ── Helpers ───────────────────────────────────────────────────────────────────
async def get_audio_from_url(url: str) -> Path:
    file_name = url.split("/")[-1]
    file_path = CACHE_DIR / file_name
    if file_path.exists():
        return file_path
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        response.raise_for_status()
        file_path.write_bytes(response.content)
    return file_path

# ── Rotas ─────────────────────────────────────────────────────────────────────
@app.get("/")
async def get_docs():
    """Documentação de uso e mapeamento de comandos."""
    return JSONResponse(content={
        "rotas": {
            "POST /tts": "Gera áudio a partir de texto",
            "POST /transcribe": "Transcreve áudio para texto (Whisper large-v3)",
        },
        "exemplo_tts": {
            "text": "Olá, esta é uma voz gerada via API.",
            "instruct": "male, portuguese accent, low pitch",
            "speed": 1.0,
        },
        "exemplo_transcribe": "Envie um arquivo de áudio via multipart/form-data no campo 'audio'.",
        "comandos_disponiveis_tradução": [
            {"portugues": pt, "tag_obrigatoria_ingles": en}
            for pt, en in TRADUCOES_PT_EN.items()
        ],
    })


@app.post("/tts")
async def generate_tts(request: TTSRequest):
    """Gera áudio sintetizado a partir de texto."""
    try:
        tags_enviadas = [t.strip().lower() for t in request.instruct.split(",")]
        tags_invalidas = [t for t in tags_enviadas if t not in VALID_INSTRUCTS]

        if tags_invalidas:
            raise HTTPException(
                status_code=400,
                detail={
                    "erro": "Tags não suportadas encontradas",
                    "invalidas": tags_invalidas,
                    "ajuda": "Consulte GET / para ver as tags válidas em inglês.",
                },
            )

        kwargs = {
            "text": request.text,
            "speed": request.speed,
            "duration": request.duration,
            "denoise": True,
            "preprocess_prompt": True,
            "postprocess_output": True,
            "inference_steps": request.steps,
            "guidance_scale": request.guidance,
            "instruct": request.instruct,
        }

        if request.ref_audio_url:
            ref_path = await get_audio_from_url(request.ref_audio_url)
            kwargs["ref_audio"] = str(ref_path)
            if request.ref_text:
                kwargs["ref_text"] = request.ref_text

        print(kwargs)
        output_results = tts_model.generate(**kwargs)
        output_audio = output_results[0] if isinstance(output_results, list) else output_results

        audio_data = (
            output_audio.detach().cpu().numpy().squeeze()
            if hasattr(output_audio, "cpu")
            else output_audio.squeeze()
        )

        buffer = io.BytesIO()
        sf.write(buffer, audio_data, 24000, format="WAV")
        buffer.seek(0)
        return Response(content=buffer.read(), media_type="audio/wav")

    except HTTPException:
        raise
    except Exception as e:
        print(f"Erro Crítico TTS: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transcribe")
async def transcribe_audio(
    audio: UploadFile = File(..., description="Arquivo de áudio (wav, mp3, ogg, flac, m4a…)"),
    language: Optional[str] = Form(
        default=None,
        description="Idioma do áudio (ex: 'pt', 'en'). Deixe vazio para detecção automática.",
    ),
    task: str = Form(
        default="transcribe",
        description="'transcribe' mantém o idioma original; 'translate' traduz para inglês.",
    ),
):
    """
    Transcreve (ou traduz) um arquivo de áudio usando Whisper large-v3.

    - **audio**: qualquer formato suportado pelo ffmpeg (wav, mp3, ogg, flac, m4a, webm…)
    - **language**: código ISO 639-1 opcional — se omitido, o Whisper detecta automaticamente
    - **task**: `transcribe` (padrão) ou `translate` (força saída em inglês)
    """
    try:
        # Salva o upload em um buffer temporário no cache
        audio_bytes = await audio.read()
        tmp_path = CACHE_DIR / f"tmp_{audio.filename}"
        tmp_path.write_bytes(audio_bytes)

        # Inferência com faster-whisper
        segments, info = whisper_model.transcribe(
            str(tmp_path),
            language=language or None,          # None → auto-detect
            task=task,                          # "transcribe" | "translate"
            beam_size=5,                        # qualidade vs velocidade
            vad_filter=True,                    # remove silêncios com VAD
            vad_parameters={"min_silence_duration_ms": 500},
        )

        # Consolida segmentos em texto completo
        segmentos_list = []
        texto_completo = []
        for seg in segments:
            texto_completo.append(seg.text.strip())
            segmentos_list.append({
                "inicio": round(seg.start, 2),
                "fim": round(seg.end, 2),
                "texto": seg.text.strip(),
            })

        # Remove arquivo temporário
        tmp_path.unlink(missing_ok=True)

        return JSONResponse(content={
            "texto": " ".join(texto_completo),
            "idioma_detectado": info.language,
            "probabilidade_idioma": round(info.language_probability, 4),
            "duracao_segundos": round(info.duration, 2),
            "segmentos": segmentos_list,
        })

    except Exception as e:
        print(f"Erro Crítico STT: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)