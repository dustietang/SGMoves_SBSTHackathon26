import os
import torch
from telegram import Update,InlineKeyboardButton,InlineKeyboardMarkup
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters,CallbackQueryHandler
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from Config import TELEGRAM_TOKEN
from rapidfuzz import process,fuzz
import re
import hashlib

device = "cuda" if torch.cuda.is_available() else "cpu"

model_id = "openai/whisper-large-v3-turbo"

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

#QnA Demo Content
QNA_DEMO_IMAGES = [
    {
        "path": "QnA images/Right Lift.JPG",
        "caption": "Go to the middle of the station and take the middle left side of the lift to the train platform."
    },
    {
        "path": "QnA images/Wrong Lift.JPG",
        "caption": "Notice! Punggol Coast Station middle right lift is under maintenance. Use the lift at middle left instead!"
    }
]

QNA_ANSWER_TEXT_EN = (
    "Go to the middle of the station and take the middle-left lift to the train platform.\n"
    "Important: The middle-right lift is under maintenance—use the middle-left lift instead."
)

QNA_ANSWER_TEXT_ZH = (
    "请走到车站中间，乘搭中间偏左的电梯前往月台。\n"
    "注意：中间偏右的电梯正在维修，请改用中间偏左的电梯。"
)

# for demo stability, we only trigger this QnA pack when question mentions these keywords
QNA_TRIGGER_KEYWORDS = ["punggol coast", "punggol", "coast", "lift", "elevator", "station"]

def is_qna_demo_question(transcript: str) -> bool:
    t = normalize_text(transcript)
    return any(k in t for k in QNA_TRIGGER_KEYWORDS)

#Transfer Telegram voice notes OGG (opus) to WAV (prefer by Whisper)
import subprocess
import uuid

TEMP_DIR = "temp_audio"
os.makedirs(TEMP_DIR, exist_ok=True)
FFMPEG_PATH = "/opt/homebrew/bin/ffmpeg"
def convert_ogg_to_wav(ogg_path):
    wav_path = ogg_path.replace(".ogg", ".wav")
    subprocess.run(
        [
            FFMPEG_PATH,
            "-y",
            "-i", ogg_path,
            "-ar", "16000",
            "-ac", "1",
            wav_path
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    return wav_path

#Whisper Transcription function
import soundfile as sf

def transcribe_wav(wav_path: str) -> str:
    audio, sr = sf.read(wav_path)

    # Convert stereo to mono if needed
    if hasattr(audio, "ndim") and audio.ndim > 1:
        audio = audio.mean(axis=1)

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            inputs["input_features"],
            language="en",
            task="transcribe"
        )

    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return text.strip()

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "👋 Hi! Welcome to SGMoves (demo version).\n\n"
        "🧭 This bot helps you explore step-by-step, accessible route guidance.\n\n"
        "You can either:\n"
        "• Send a voice note, or\n"
        "• Use the buttons below."
    )
    await update.message.reply_text(welcome_text, reply_markup=build_start_menu_keyboard())

#handler for start menu
async def handle_start_menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    if query.data == "start_route":
        # Force a stable demo route confirmation (no voice needed)
        context.user_data["intent"] = "route"
        context.user_data["last_transcript"] = "[BUTTON FLOW] route demo"

        from_place = "SIT Campus"
        to_place = "Waterway Point Mall"
        context.user_data["from_place"] = from_place
        context.user_data["to_place"] = to_place

        msg = f'You want to go from <b>{from_place}</b> to <b>{to_place}</b>.'
        await query.message.reply_html(msg, reply_markup=build_confirm_keyboard())
        return

    if query.data == "start_qna":
        # Force a stable demo QnA confirmation (no voice needed)
        context.user_data["intent"] = "qna"
        context.user_data["last_transcript"] = "[BUTTON FLOW] qna demo"

        question = "Which lift should I take when I arrive at Punggol Coast Station?"
        context.user_data["question"] = question

        msg = f'You are asking: <b>{question}</b>'
        await query.message.reply_html(msg, reply_markup=build_confirm_keyboard())
        return

#known places dictionary + aliases (for demo purpose)

KNOWN_PLACES = [
    "Punggol MRT",
    "SIT Campus",
    "Waterway Point Mall",
]

ALIASES = {
    # Punggol MRT
    "punggol": "Punggol MRT",
    "ponggo": "Punggol MRT",
    "punggo": "Punggol MRT",

    # SIT Campus
    "sit": "SIT Campus",
    "sip": "SIT Campus",
    "sit campus": "SIT Campus",
    "sip campus": "SIT Campus",

    # Waterway Point Mall
    "waterway": "Waterway Point Mall",
    "waterway mall": "Waterway Point Mall",
    "waterway point": "Waterway Point Mall",
    "waterway point mall": "Waterway Point Mall",
    "water way": "Waterway Point Mall",
    "water way mall": "Waterway Point Mall",
    "water way point mall": "Waterway Point Mall",
    "water way more": "Waterway Point Mall",
}

#normalization + place correction helpers
def normalize_text(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t

def correct_place(raw_phrase: str, threshold: int = 70):
    phrase = normalize_text(raw_phrase)

    # Alias match (deterministic, for demo purposes)
    if phrase in ALIASES:
        return ALIASES[phrase]

    # Fuzzy match (returns best candidate)
    match = process.extractOne(phrase, KNOWN_PLACES, scorer=fuzz.WRatio)
    if not match:
        return None

    best_place, score, _ = match
    if score >= threshold:
        return best_place
    return None

#Intent Detection (route vs QnA)
def detect_intent(text: str) -> str:
    t = normalize_text(text)

    route_cues = ["how to get", "get to", "go to", "directions", "route", "from", "to"]
    qna_cues = ["where is", "what is", "how do i", "can i", "lift", "elevator", "toilet", "accessible"]

    route_score = sum(1 for k in route_cues if k in t)
    qna_score = sum(1 for k in qna_cues if k in t)

    if route_score >= qna_score and route_score > 0:
        return "route"
    return "qna"

#Route Destination Extraction
def extract_route_places(transcript: str):
    t = normalize_text(transcript)

    # Pattern: from X to Y
    if "from" in t and "to" in t:
        after_from = t.split("from", 1)[1]
        from_part, to_part = after_from.split("to", 1)

        from_place = correct_place(from_part.strip())
        to_place = correct_place(to_part.strip())

        return from_place, to_place

    # Fallback: pick top 2 matches for the whole transcript
    ranked = process.extract(t, KNOWN_PLACES, scorer=fuzz.WRatio, limit=2)
    if len(ranked) == 2:
        return ranked[0][0], ranked[1][0]
    if len(ranked) == 1:
        return None, ranked[0][0]
    return None, None


#Incline Button
def build_confirm_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("Confirm", callback_data="confirm"),
         InlineKeyboardButton("Re-enter", callback_data="reenter")]
    ])

def build_start_menu_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🧭 Show me a route", callback_data="start_route")],
        [InlineKeyboardButton("ℹ️ Show me an info query", callback_data="start_qna")]
    ])


#Handle Telegram Voice Messages
async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Received your message. Processing now...")

    voice = update.message.voice
    tg_file = await voice.get_file()

    ogg_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}.ogg")
    await tg_file.download_to_drive(ogg_path)

    wav_path = convert_ogg_to_wav(ogg_path)

    try:
        transcript = transcribe_wav(wav_path)
        intent = detect_intent(transcript)

        context.user_data["last_transcript"] = transcript
        context.user_data["intent"] = intent

        if intent == "route":
            from_place, to_place = extract_route_places(transcript)
            context.user_data["from_place"] = from_place
            context.user_data["to_place"] = to_place

            # Demo-stable defaults (reduces instability)
            if from_place is None:
                from_place = "SIT Campus"  # default for demo
            if to_place is None:
                to_place = "Waterway Point Mall"
            msg = f'You want to go from <b>{from_place}</b> to <b>{to_place}</b>.'

            await update.message.reply_html(msg, reply_markup=build_confirm_keyboard())

        else:
            # QnA: confirm the interpreted question text
            context.user_data["question"] = transcript
            msg = f'You are asking: <b>{transcript}</b>'
            await update.message.reply_html(msg, reply_markup=build_confirm_keyboard())


    except Exception as e:
        print("Transcription error:", repr(e))
        await update.message.reply_text("Sorry—transcription failed. Check your console logs.")

    finally:
        # Cleanup
        for p in [ogg_path, wav_path]:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except:
                pass

#callback handler to print Confirm / Re-enter
async def handle_confirmation(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    choice = query.data
    intent = context.user_data.get("intent")
    transcript = context.user_data.get("last_transcript")

    # ----------------------
    # USER CLICKS CONFIRM
    # ----------------------
    if choice == "confirm":

        # ROUTE CONFIRMATION
        if intent == "route":
            from_place = context.user_data.get("from_place")
            to_place = context.user_data.get("to_place")

            print(f"[CONFIRMED][ROUTE] from={from_place} to={to_place}")
            print(f"[TRANSCRIPT] {transcript}")

            # Route starts
            context.user_data["active_route_id"] = "sit_to_waterway_point_mall"
            context.user_data["active_step_index"] = 0

            await query.edit_message_text("Confirmed. Starting route now…")
            await send_route_step(query, context)
            return

        # QNA CONFIRMATION
        else:
            question = context.user_data.get("question")
            print(f"[CONFIRMED][QNA] question={question}")

            await query.edit_message_text("Confirmed. Generating your answer now…")

            if question and is_qna_demo_question(question):
                await send_qna_demo_pack(query.message, context)
            else:
                await query.message.reply_text(
                    "For this demo, please ask: 'Which lift should I take when I arrive at Punggol Coast Station?'"
                )
            return

    # ----------------------
    # USER CLICKS RE-ENTER
    # ----------------------
    if choice == "reenter":
        print(f"[RE-ENTER] intent={intent} | transcript={transcript}")
        await query.edit_message_text("Okay — please send another voice note, or type /start to use the demo buttons.")
        return


#routes_json
import json

with open("routes.json", "r") as f:
    ROUTES = json.load(f)

def build_step_nav_keyboard(route_id: str, step_index: int, total_steps: int):
    # Row 1: navigation
    if step_index == total_steps - 1:
        nav_row = [InlineKeyboardButton("I have arrived my destination 🏁", callback_data="route_arrived")]
    else:
        nav_row = []
        if step_index > 0:
            nav_row.append(InlineKeyboardButton("Previous", callback_data="route_prev"))
        nav_row.append(InlineKeyboardButton("Next", callback_data="route_next"))

    # Row 2: audio buttons (always available)
    audio_row = [
        InlineKeyboardButton("🔊 EN", callback_data=f"tts_en_{step_index}"),
        InlineKeyboardButton("🔊 中文", callback_data=f"tts_zh_{step_index}")
    ]

    return InlineKeyboardMarkup([nav_row, audio_row])

def build_rating_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("1", callback_data="rate_1"),
            InlineKeyboardButton("2", callback_data="rate_2"),
            InlineKeyboardButton("3", callback_data="rate_3"),
            InlineKeyboardButton("4", callback_data="rate_4"),
            InlineKeyboardButton("5", callback_data="rate_5"),
        ]
    ])

async def send_route_step(update_or_query, context: ContextTypes.DEFAULT_TYPE):
    route_id = context.user_data.get("active_route_id")
    step_index = context.user_data.get("active_step_index", 0)

    route = ROUTES[route_id]
    steps = route["steps"]
    total = len(steps)

    step = steps[step_index]
    caption = f"{step['text']}  ({step_index+1}/{total})"
    keyboard = build_step_nav_keyboard(route_id, step_index, total)

    # update_or_query can be Update (voice flow) OR CallbackQuery (button flow)
    if hasattr(update_or_query, "message") and update_or_query.message:
        # Standard message context
        if step.get("image"):
            with open(step["image"], "rb") as img:
                await update_or_query.message.reply_photo(photo=img, caption=caption, reply_markup=keyboard)
        else:
            await update_or_query.message.reply_text(caption, reply_markup=keyboard)
    else:
        # CallbackQuery context
        query = update_or_query
        # Edit text is easier than edit media; for demo, send new messages (stable)
        if step.get("image"):
            with open(step["image"], "rb") as img:
                await query.message.reply_photo(photo=img, caption=caption, reply_markup=keyboard)
        else:
            await query.message.reply_text(caption, reply_markup=keyboard)

#for audio output, TTS config
TTS_DIR = "temp_tts"
os.makedirs(TTS_DIR, exist_ok=True)

VOICE_EN = "Samantha"
VOICE_ZH = "Tingting"

def strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()

def tts_cache_path(route_id: str, step_index: int, lang: str, text: str) -> str:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
    return os.path.join(TTS_DIR, f"{route_id}_step{step_index+1:02d}_{lang}_{h}.ogg")

def qna_tts_cache_path(lang: str, text: str) -> str:
    h = hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
    return os.path.join(TTS_DIR, f"qna_{lang}_{h}.ogg")

def generate_tts_ogg(text: str, out_ogg_path: str, lang: str):
    voice = VOICE_EN if lang == "en" else VOICE_ZH
    aiff_path = out_ogg_path.replace(".ogg", ".aiff")

    # 1) macOS TTS to AIFF
    subprocess.run(
        ["say", "-v", voice, "-o", aiff_path, text],
        check=True
    )

    # 2) Convert to OGG/Opus for Telegram voice
    subprocess.run(
        [
            FFMPEG_PATH,
            "-y",
            "-i", aiff_path,
            "-c:a", "libopus",
            "-b:a", "32k",
            "-ar", "48000",
            out_ogg_path
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    # cleanup intermediate
    try:
        os.remove(aiff_path)
    except:
        pass

async def handle_tts(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    route_id = context.user_data.get("active_route_id")
    if not route_id:
        await query.message.reply_text("No active route. Please start a route first.")
        return

    # callback_data format: tts_en_0 or tts_zh_12
    parts = query.data.split("_")
    lang = "en" if parts[1] == "en" else "zh"
    step_index = int(parts[2])

    route = ROUTES[route_id]
    step = route["steps"][step_index]

    # pick correct text field
    if lang == "en":
        text = strip_html(step.get("text_en", ""))
    else:
        text = strip_html(step.get("text_zh", ""))

    if not text:
        await query.message.reply_text("No audio text found for this step.")
        return

    out_ogg = tts_cache_path(route_id, step_index, lang, text)

    try:
        if not os.path.exists(out_ogg):
            generate_tts_ogg(text=text, out_ogg_path=out_ogg, lang=lang)

        with open(out_ogg, "rb") as f:
            await query.message.reply_voice(voice=f)

        print(f"[TTS] sent lang={lang} step={step_index+1} file={out_ogg}")

    except Exception as e:
        print("TTS error:", repr(e))
        await query.message.reply_text("Sorry—audio generation failed. Check your console logs.")


#Add a callback handler:
async def handle_route_nav(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    if query.data == "route_arrived":
        # Disable buttons on the last step message so it can't be pressed again
        await query.edit_message_reply_markup(reply_markup=None)

        context.user_data["awaiting_feedback"] = True
        print("[ROUTE] User arrived. Asking for rating + feedback.")

        await query.message.reply_text(
            "You’ve arrived. How satisfied are you with this route guidance? (1 = low, 5 = high)",
            reply_markup=build_rating_keyboard()
        )
        await query.message.reply_text("Please type any feedback (optional).")
        return

    route_id = context.user_data.get("active_route_id")
    if not route_id:
        await query.message.reply_text("No active route. Please confirm a route first.")
        return

    steps = ROUTES[route_id]["steps"]
    idx = context.user_data.get("active_step_index", 0)

    if query.data == "route_next" and idx < len(steps) - 1:
        idx += 1
    elif query.data == "route_prev" and idx > 0:
        idx -= 1

    context.user_data["active_step_index"] = idx
    print(f"[ROUTE] navigation: step={idx+1}/{len(steps)}")
    await send_route_step(query, context)

    # User clicks "I have arrived" on the last step
    if query.data == "route_arrived":
        context.user_data["awaiting_feedback"] = True
        print("[ROUTE] User arrived. Asking for rating + feedback.")

        await query.message.reply_text(
            "You’ve arrived. How satisfied are you with this route guidance? (1 = low, 5 = high)",
            reply_markup=build_rating_keyboard()
        )
        await query.message.reply_text("Please type any feedback (optional).")
        return

#Add a QnA TTS callback handler
async def handle_qna_tts(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    lang = "en" if query.data.endswith("_en") else "zh"
    text = QNA_ANSWER_TEXT_EN if lang == "en" else QNA_ANSWER_TEXT_ZH

    out_ogg = qna_tts_cache_path(lang, text)

    try:
        if not os.path.exists(out_ogg):
            generate_tts_ogg(text=text, out_ogg_path=out_ogg, lang=lang)

        with open(out_ogg, "rb") as f:
            await query.message.reply_voice(voice=f)

        print(f"[QNA TTS] sent lang={lang} file={out_ogg}")

    except Exception as e:
        print("QNA TTS error:", repr(e))
        await query.message.reply_text("Sorry—audio generation failed. Check your console logs.")

#for users rating
async def handle_rating(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    rating = query.data.replace("rate_", "")
    context.user_data["rating"] = int(rating)

    ctx = context.user_data.get("feedback_context", "unknown")
    print(f"[RATING] context={ctx} rating={rating}")

    await query.edit_message_text(
        f"Thanks! You rated this {rating}/5. Please type any feedback (optional)."
    )
    context.user_data["awaiting_feedback"] = True

#for user feedback
async def handle_text_feedback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.user_data.get("awaiting_feedback"):
        return

    feedback = (update.message.text or "").strip()
    context.user_data["feedback"] = feedback
    context.user_data["awaiting_feedback"] = False

    rating = context.user_data.get("rating", None)
    route_id = context.user_data.get("active_route_id", None)
    ctx = context.user_data.get("feedback_context", "unknown")
    print(f"[FEEDBACK] context={ctx} route_id={route_id} rating={rating} feedback={feedback}")
    context.user_data["feedback_context"] = None

    await update.message.reply_text("Thank you — feedback received.")

#QnA Demo Structure
def build_qna_audio_keyboard():
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🔊 EN", callback_data="qna_tts_en"),
            InlineKeyboardButton("🔊 中文", callback_data="qna_tts_zh")
        ]
    ])

async def send_qna_demo_pack(message, context: ContextTypes.DEFAULT_TYPE):
    # Mark this as QnA so rating/feedback logs correctly
    context.user_data["feedback_context"] = "qna"

    # 1) Send the two images with captions
    for item in QNA_DEMO_IMAGES:
        path = item["path"]
        caption = item["caption"]

        if not os.path.exists(path):
            await message.reply_text(f"Image not found on disk: {path}")
            continue

        with open(path, "rb") as img:
            await message.reply_photo(photo=img, caption=caption)

    # 2) AFTER images, show audio buttons
    await message.reply_text(
        "Tap to hear the guidance audio:",
        reply_markup=build_qna_audio_keyboard()
    )

    # 3) Rating + feedback prompt
    context.user_data["awaiting_feedback"] = True
    await message.reply_text(
        "Rate how useful is this message? (1 = low, 5 = high)",
        reply_markup=build_rating_keyboard()
    )
    await message.reply_text("Give us any feedback (optional).")

def main():
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))

    # start menu
    app.add_handler(CallbackQueryHandler(handle_start_menu, pattern=r"^start_(route|qna)$"))
    # Route nav (prev/next/arrived)
    app.add_handler(CallbackQueryHandler(handle_route_nav, pattern="^route_(next|prev|arrived)$"))
    # TTS Output
    app.add_handler(CallbackQueryHandler(handle_tts, pattern=r"^tts_(en|zh)_\d+$"))
    # TTS Output (QnA)
    app.add_handler(CallbackQueryHandler(handle_qna_tts, pattern=r"^qna_tts_(en|zh)$"))
    # Ratings
    app.add_handler(CallbackQueryHandler(handle_rating, pattern="^rate_[1-5]$"))

    # Confirm / Re-enter (generic)
    app.add_handler(CallbackQueryHandler(handle_confirmation))

    # Feedback text
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_feedback))

    app.run_polling()

if __name__ == "__main__":
    main()
