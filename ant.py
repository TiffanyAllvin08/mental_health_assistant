import gradio as gr
import pandas as pd
import os
import random
from PIL import Image
import torch
from transformers import pipeline
import scipy.io.wavfile as wavfile

# ======= SETUP =======
device = 0 if torch.cuda.is_available() else -1

# Image captioning
caption_pipeline = pipeline(
    "image-to-text",
    model="Salesforce/blip-image-captioning-large",
    device=device
)

# Text-to-speech
tts_pipeline = pipeline(
    "text-to-speech",
    model="kakao-enterprise/vits-ljs"
)

# Storage files
MOOD_FILE = "mood_history.csv"
CAPTION_FILE = "captions_history.csv"
TASK_FILE = "tasks.csv"

# Create CSVs if not exist
for f, cols in [(MOOD_FILE, ["Date", "Mood"]), (CAPTION_FILE, ["Image", "Caption", "Story"]), (TASK_FILE, ["Task", "Status"])]:
    if not os.path.exists(f):
        pd.DataFrame(columns=cols).to_csv(f, index=False)

# Simple login credentials (demo)
USER_CREDENTIALS = {"user": "password123"}

# ======= FUNCTIONS =======

# --- Login ---
def login(username, password):
    if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
        return True, gr.update(visible=True)
    else:
        return False, gr.update(visible=False)

# --- Mood Tracker ---
def add_mood(mood):
    df = pd.read_csv(MOOD_FILE)
    df.loc[len(df)] = [pd.Timestamp.now(), mood]
    df.to_csv(MOOD_FILE, index=False)
    return df.to_string(index=False)

# --- Image Caption + Narration ---
def generate_audio(text):
    tts_output = tts_pipeline(text)
    wavfile.write("output.wav", rate=tts_output["sampling_rate"], data=tts_output["audio"][0])
    return "output.wav"

def caption_and_narrate(pil_image):
    caption = caption_pipeline(images=pil_image)[0]["generated_text"]
    story = f"Short story: {caption}"  # Simple story generation
    audio_file = generate_audio(caption)
    # Save to CSV
    df = pd.read_csv(CAPTION_FILE)
    df.loc[len(df)] = ["Uploaded Image", caption, story]
    df.to_csv(CAPTION_FILE, index=False)
    return audio_file, caption, story

# --- Meditation Music ---
meditation_tracks = [
    "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-1.mp3",
    "https://www.soundhelix.com/examples/mp3/SoundHelix-Song-2.mp3"
]

def get_random_meditation():
    return random.choice(meditation_tracks)

# --- Calming Story ---
calming_stories = [
    "Once upon a time, a gentle breeze whispered through the trees...",
    "In a quiet village, everyone woke up to birds singing..."
]

def get_random_story():
    return random.choice(calming_stories)

# --- Positive Quotes ---
positive_quotes = [
    "Believe in yourself!",
    "Every day is a new opportunity.",
    "You are stronger than you think."
]

def get_random_quote():
    return random.choice(positive_quotes)

# --- Daily Task Tracker ---
def add_task(task):
    df = pd.read_csv(TASK_FILE)
    df.loc[len(df)] = [task, "Pending"]
    df.to_csv(TASK_FILE, index=False)
    return df.to_string(index=False)

def mark_task_done(task_name):
    df = pd.read_csv(TASK_FILE)
    df.loc[df["Task"]==task_name, "Status"] = "Done"
    df.to_csv(TASK_FILE, index=False)
    return df.to_string(index=False)

# ======= GRADIO UI =======
with gr.Blocks() as demo:
    login_success = gr.State(False)

    # --- Login ---
    with gr.Row():
        username = gr.Textbox(label="Username")
        password = gr.Textbox(label="Password", type="password")
        login_btn = gr.Button("Login")
    login_status = gr.Textbox(label="Login Status", interactive=False)
    
    main_tabs = gr.Tabs(visible=False)
    
    def login_action(u, p):
        success, visibility = login(u, p)
        if success:
            return "Login Successful!", visibility
        else:
            return "Login Failed!", gr.update(visible=False)
    
    login_btn.click(login_action, inputs=[username, password], outputs=[login_status, main_tabs])
    
    with main_tabs:
        # --- Mood Tracker ---
        with gr.Tab("Mood Tracker"):
            mood_input = gr.Dropdown(choices=["😞 Sad","😐 Neutral","😊 Happy","😁 Excited"], label="Select Mood")
            mood_btn = gr.Button("Add Mood")
            mood_output = gr.Textbox(label="Mood History")
            mood_btn.click(add_mood, inputs=[mood_input], outputs=[mood_output])
        
        # --- Image Caption + Narration ---
        with gr.Tab("Image Caption"):
            img_input = gr.Image(label="Upload Image", type="pil")
            caption_btn = gr.Button("Generate Caption & Narration")
            audio_output = gr.Audio(label="Narration")
            caption_text = gr.Textbox(label="Caption")
            story_text = gr.Textbox(label="Story")
            caption_btn.click(caption_and_narrate, inputs=[img_input], outputs=[audio_output, caption_text, story_text])
        
        # --- Meditation Music ---
        with gr.Tab("Meditation Music"):
            music_btn = gr.Button("Play Random Meditation Track")
            music_output = gr.Audio(label="Meditation Music")
            music_btn.click(get_random_meditation, inputs=[], outputs=[music_output])
        
        # --- Calming Story ---
        with gr.Tab("Calming Story"):
            story_btn = gr.Button("Get Calming Story")
            story_output = gr.Textbox(label="Story")
            story_btn.click(get_random_story, inputs=[], outputs=[story_output])
        
        # --- Positive Quotes ---
        with gr.Tab("Positive Quotes"):
            quote_btn = gr.Button("Get Positive Quote")
            quote_output = gr.Textbox(label="Quote")
            quote_btn.click(get_random_quote, inputs=[], outputs=[quote_output])
        
        # --- Daily Tasks ---
        with gr.Tab("Daily Tasks"):
            task_input = gr.Textbox(label="New Task")
            task_add_btn = gr.Button("Add Task")
            task_mark_btn = gr.Button("Mark Task Done")
            task_output = gr.Textbox(label="Tasks")
            
            task_add_btn.click(add_task, inputs=[task_input], outputs=[task_output])
            task_mark_btn.click(mark_task_done, inputs=[task_input], outputs=[task_output])

demo.launch()
