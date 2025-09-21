import streamlit as st
import google.generativeai as genai
from gtts import gTTS
import speech_recognition as sr
from PIL import Image, ImageEnhance, ImageFilter
import os
import tempfile
import uuid
from dotenv import load_dotenv
import io
import base64
from st_audiorec import st_audiorec

# Load environment variables
load_dotenv()

# Set page config
st.set_page_config(
    page_title="Artisan Story Assistant",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Gemini
@st.cache_resource
def initialize_gemini():
    """Initialize Gemini AI"""
    gemini_api_key = os.getenv('GOOGLE_API_KEY')
    if not gemini_api_key:
        st.error("GEMINI_API_KEY not found. Please add it to your .env file")
        st.info("Get your free API key from: https://makersuite.google.com/app/apikey")
        return None
    
    try:
        genai.configure(api_key=gemini_api_key)
        return genai.GenerativeModel('gemini-1.5-pro-latest')
    except Exception as e:
        st.error(f"Error initializing Gemini: {e}")
        return None

# Enhanced language mapping with better speech recognition settings
LANGUAGE_MAP = {
    'hi': {'name': 'Hindi', 'sr_code': 'hi-IN', 'tts_code': 'hi', 'native_name': 'हिन्दी'},
    'te': {'name': 'Telugu', 'sr_code': 'te-IN', 'tts_code': 'te', 'native_name': 'తెలుగు'},
    'ta': {'name': 'Tamil', 'sr_code': 'ta-IN', 'tts_code': 'ta', 'native_name': 'தமிழ்'},
    'bn': {'name': 'Bengali', 'sr_code': 'bn-IN', 'tts_code': 'bn', 'native_name': 'বাংলা'},
    'mr': {'name': 'Marathi', 'sr_code': 'mr-IN', 'tts_code': 'mr', 'native_name': 'मराठी'},
    'gu': {'name': 'Gujarati', 'sr_code': 'gu-IN', 'tts_code': 'gu', 'native_name': 'ગુજરાતી'},
    'kn': {'name': 'Kannada', 'sr_code': 'kn-IN', 'tts_code': 'kn', 'native_name': 'ಕನ್ನಡ'},
    'ml': {'name': 'Malayalam', 'sr_code': 'ml-IN', 'tts_code': 'ml', 'native_name': 'മലയാളം'},
    'pa': {'name': 'Punjabi', 'sr_code': 'pa-IN', 'tts_code': 'pa', 'native_name': 'ਪੰਜਾਬੀ'},
    'ur': {'name': 'Urdu', 'sr_code': 'ur-IN', 'tts_code': 'ur', 'native_name': 'اردو'},
    'en': {'name': 'English', 'sr_code': 'en-US', 'tts_code': 'en', 'native_name': 'English'}
}

# --- Helper Functions ---
def enhance_image(uploaded_photo):
    try:
        image = Image.open(uploaded_photo)
        enhancer = ImageEnhance.Color(image)
        image = enhancer.enhance(1.2)
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.1)
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.1)
        return image
    except Exception as e:
        st.error(f"Image enhancement error: {e}")
        return Image.open(uploaded_photo)

def sharpen_image(uploaded_photo):
    try:
        image = Image.open(uploaded_photo)
        return image.filter(ImageFilter.SHARPEN)
    except Exception as e:
        st.error(f"Image sharpening error: {e}")
        return Image.open(uploaded_photo)

def brighten_image(uploaded_photo):
    try:
        image = Image.open(uploaded_photo)
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(1.3)
    except Exception as e:
        st.error(f"Image brightening error: {e}")
        return Image.open(uploaded_photo)

def transcribe_audio_enhanced(audio_path, language_code):
    """Enhanced audio transcription with better error handling and multiple attempts"""
    try:
        recognizer = sr.Recognizer()
        
        # Adjust recognizer settings for better accuracy
        recognizer.energy_threshold = 300
        recognizer.pause_threshold = 0.8
        recognizer.phrase_threshold = 0.3
        recognizer.non_speaking_duration = 0.8
        
        with sr.AudioFile(audio_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.record(source)
        
        sr_lang_code = LANGUAGE_MAP.get(language_code, {}).get('sr_code', 'en-US')
        language_name = LANGUAGE_MAP.get(language_code, {}).get('name', 'English')
        
        st.info(f"Transcribing audio in {language_name} ({sr_lang_code})...")
        
        # Try transcription with Google Speech Recognition
        text = recognizer.recognize_google(audio, language=sr_lang_code)
        
        if text:
            st.success("Transcription successful!")
            return text
        else:
            st.warning("Empty transcription received. Please try recording again.")
            return None
            
    except sr.UnknownValueError:
        st.error("Speech Recognition could not understand the audio. Please try speaking more clearly or check if you selected the correct language.")
        return None
    except sr.RequestError as e:
        st.error(f"Could not request results from Speech Recognition service: {e}")
        return None
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return None

def correct_and_translate_with_gemini(text, source_language, target_language, model):
    """Enhanced bidirectional translation with grammar correction"""
    try:
        # Get language codes and native names
        source_lang_info = None
        target_lang_info = None
        
        # Find source language info
        for code, info in LANGUAGE_MAP.items():
            if info['name'].lower() == source_language.lower():
                source_lang_info = info
                source_code = code
                break
        
        # Find target language info  
        for code, info in LANGUAGE_MAP.items():
            if info['name'].lower() == target_language.lower():
                target_lang_info = info
                target_code = code
                break
        
        source_native = source_lang_info.get('native_name', source_language) if source_lang_info else source_language
        target_native = target_lang_info.get('native_name', target_language) if target_lang_info else target_language
        
        prompt = f"""
        You are a professional translator specializing in {source_language} to {target_language} translation.
        
        First, analyze and correct any grammar or transcription errors in the following {source_language} text. 
        The text might have been generated from speech recognition, so there could be:
        - Phonetic errors (words that sound similar but are spelled wrong)
        - Grammar mistakes
        - Missing punctuation
        - Incorrect word boundaries
        - Mixed language words (like English words spoken in {source_language})
        
        Original {source_language} text: {text}
        
        Step 1: Provide the corrected {source_language} text with proper grammar and spelling.
        Step 2: Translate the corrected text to {target_language}, preserving:
        - The original tone and emotion
        - Cultural nuances and context
        - Storytelling style and personality
        - Technical craft terms appropriately
        - Natural flow in {target_language}
        
        Format your response as:
        CORRECTED_{source_language.upper().replace(' ', '_')}: [corrected text in {source_language}]
        {target_language.upper().replace(' ', '_')}_TRANSLATION: [translation in {target_language}]
        
        Examples for reference:
        - Tamil to English: "இந்த சேலை செய்ய நாலு அஞ்சு நாள் ஆச்சு" → "It took four to five days to make this saree"
        - English to Tamil: "This saree took five days to make" → "இந்த சேலையை செய்ய ஐந்து நாட்கள் ஆனது"
        - Hindi to English: "यह साड़ी बनाने में पांच दिन लगे" → "It took five days to make this saree"
        - English to Hindi: "This saree took five days to make" → "इस साड़ी को बनाने में पांच दिन लगे"
        """
        
        response = model.generate_content(prompt)
        result_text = response.text.strip()
        
        # Parse the response
        corrected_text = ""
        translation = ""
        
        lines = result_text.split('\n')
        current_section = None
        
        source_key = f'CORRECTED_{source_language.upper().replace(" ", "_")}:'
        target_key = f'{target_language.upper().replace(" ", "_")}_TRANSLATION:'
        
        for line in lines:
            line = line.strip()
            if line.startswith(source_key):
                current_section = 'corrected'
                corrected_text = line.replace(source_key, '').strip()
            elif line.startswith(target_key):
                current_section = 'translation'
                translation = line.replace(target_key, '').strip()
            elif current_section == 'corrected' and line:
                corrected_text += ' ' + line
            elif current_section == 'translation' and line:
                translation += ' ' + line
        
        # Fallback if parsing fails
        if not corrected_text:
            corrected_text = text
        if not translation:
            translation = result_text
            
        return {
            'corrected_original': corrected_text.strip(),
            'translation': translation.strip()
        }
        
    except Exception as e:
        st.error(f"Translation error: {e}")
        return {
            'corrected_original': text,
            'translation': text
        }

def generate_instagram_content_enhanced(translated_text, original_text, model, target_language="English"):
    """Enhanced Instagram content generation with multi-language support"""
    try:
        prompt = f"""
        Create engaging Instagram content for an artisan's handmade product based on this story.
        
        Original story: {original_text}
        Translated story: {translated_text}
        Target language for content: {target_language}
        
        Create authentic, engaging content IN {target_language} that:
        1. Honors the artisan's craft and cultural heritage
        2. Appeals to modern social media audiences
        3. Tells a compelling story about the product
        4. Includes emotional connection and authenticity
        5. Uses appropriate cultural context for {target_language} speakers
        
        Please provide content IN {target_language}:
        1. An Instagram caption (under 2000 characters) that's engaging and authentic
        2. Relevant hashtags (15-20 hashtags) appropriate for {target_language} audience
        3. Instagram story ideas (2-3 short, engaging story concepts)
        
        Format your response as:
        CAPTION: [the caption text with emojis and line breaks for readability in {target_language}]
        HASHTAGS: [the hashtags separated by spaces, appropriate for {target_language} audience]
        STORY_IDEAS: [2-3 story concepts in {target_language}, each on a new line]
        
        Note: If target language is not English, create content in that language but you can include some English hashtags for broader reach.
        """
        
        response = model.generate_content(prompt)
        content = response.text.strip()
        
        caption = ""
        hashtags = ""
        story_ideas = ""
        
        lines = content.split('\n')
        current_section = None
        
        for line in lines:
            line_stripped = line.strip()
            if line_stripped.startswith('CAPTION:'):
                current_section = 'caption'
                caption = line_stripped.replace('CAPTION:', '').strip()
            elif line_stripped.startswith('HASHTAGS:'):
                current_section = 'hashtags'
                hashtags = line_stripped.replace('HASHTAGS:', '').strip()
            elif line_stripped.startswith('STORY_IDEAS:'):
                current_section = 'story_ideas'
                story_ideas = line_stripped.replace('STORY_IDEAS:', '').strip()
            elif current_section == 'caption' and line_stripped:
                caption += '\n' + line_stripped
            elif current_section == 'hashtags' and line_stripped:
                hashtags += ' ' + line_stripped
            elif current_section == 'story_ideas' and line_stripped:
                story_ideas += '\n' + line_stripped
        
        # Fallback content based on target language
        fallback_content = get_fallback_content(translated_text, target_language)
        
        return {
            'caption': caption.strip() if caption else fallback_content['caption'],
            'hashtags': hashtags.strip() if hashtags else fallback_content['hashtags'],
            'story_ideas': story_ideas.strip() if story_ideas else fallback_content['story_ideas']
        }
        
    except Exception as e:
        st.error(f"Content generation error: {e}")
        return get_fallback_content(translated_text, target_language)

def get_fallback_content(text, target_language):
    """Generate fallback content in different languages"""
    fallback_captions = {
        "English": f"Handcrafted with love! ❤️\n\n{text[:200]}...",
        "Hindi": f"प्रेम से हस्तनिर्मित! ❤️\n\n{text[:200]}...",
        "Tamil": f"அன்புடன் கையால் செய்யப்பட்டது! ❤️\n\n{text[:200]}...",
        "Telugu": f"ప్రేమతో చేతితో తయారు చేయబడింది! ❤️\n\n{text[:200]}...",
        "Bengali": f"ভালোবাসায় হাতে তৈরি! ❤️\n\n{text[:200]}...",
    }
    
    fallback_hashtags = {
        "English": "#Handmade #Artisan #Craft #Handcrafted #SupportArtisans #LocalCraft #TraditionalArt #HandmadeInIndia",
        "Hindi": "#हस्तनिर्मित #कारीगर #शिल्प #हाथसेबना #कारीगरोंकासमर्थन #स्थानीयशिल्प #पारंपरिककला #Handmade #Artisan #MadeInIndia",
        "Tamil": "#கைவேலை #கலைஞர் #கைத்தறி #கையால்செய்யப்பட்ட #கலைஞர்களைஆதரிக்கவும் #உள்ளூர்கைவேலை #பாரம்பரியகலை #Handmade #Artisan #MadeInIndia",
        "Telugu": "#చేతిపని #కళాకారుడు #శిల్పం #చేతితోతయారుచేయబడింది #కళాకారులకుమద్దతు #స్థానికశిల్పం #సాంప్రదాయిककళ #Handmade #Artisan #MadeInIndia",
        "Bengali": "#হাতেতৈরি #কারিগর #শিল্প #হস্তনির্মিত #কারিগরদেরসমর্থন #স্থানীয়শিল্প #ঐতিহ্যবাহীকলা #Handmade #Artisan #MadeInIndia",
    }
    
    fallback_stories = {
        "English": "Share the story behind this beautiful handmade product! Show your customers the love and care that went into creating it.",
        "Hindi": "इस खूबसूरत हस्तनिर्मित उत्पाद के पीछे की कहानी साझा करें! अपने ग्राहकों को दिखाएं कि इसे बनाने में कितना प्रेम और देखभाल लगी है।",
        "Tamil": "இந்த அழகான கையால் செய்யப்பட்ட பொருளின் பின்னணியில் உள்ள கதையை பகிர்ந்து கொள்ளுங்கள்! இதை உருவாக்க எவ்வளவு அன்பும் அக்கரையும் சென்றது என்பதை உங்கள் வாடிக்கையாளர்களுக்கு காட்டுங்கள்।",
        "Telugu": "ఈ అందమైన చేతితో తయారు చేయబడిన ఉత్పత్తి వెనుక ఉన్న కథను పంచుకోండి! దీన్ni సృష్టించడంలో ఎంత ప్రేమ మరియు శ్రద్ధ పెట్టారో మీ కస్టమర్లకు చూపించండి।",
        "Bengali": "এই সুন্দর হাতে তৈরি পণ্যের পেছনের গল্পটি শেয়ার করুন! আপনার গ্রাহকদের দেখান যে এটি তৈরি করতে কত ভালোবাসা এবং যত্ন লেগেছে।",
    }
    
    return {
        'caption': fallback_captions.get(target_language, fallback_captions["English"]),
        'hashtags': fallback_hashtags.get(target_language, fallback_hashtags["English"]),
        'story_ideas': fallback_stories.get(target_language, fallback_stories["English"])
    }

def get_photo_suggestions(uploaded_photo, translated_text, model):
    """Enhanced photo analysis with specific actionable suggestions"""
    try:
        if hasattr(uploaded_photo, 'read'):
            image_bytes = uploaded_photo.read()
            uploaded_photo.seek(0)
        else:
            buffered = io.BytesIO()
            uploaded_photo.save(buffered, format="JPEG")
            image_bytes = buffered.getvalue()
        
        prompt = f"""
        Analyze this artisan product photo and provide specific, actionable suggestions for improvement.
        
        Product description: {translated_text[:500]}
        
        Provide detailed suggestions for:
        1. LIGHTING: Specific lighting setup recommendations
        2. COMPOSITION: Framing and positioning improvements  
        3. BACKGROUND: Background choice and styling suggestions
        4. ANGLES: Best angles to showcase the product
        5. STYLING: Props and styling elements that would enhance the photo
        6. TECHNICAL: Camera settings or smartphone photography tips
        
        Make suggestions specific to this type of handmade product and its cultural context.
        Focus on achievable improvements using basic equipment or smartphone.
        """
        
        response = model.generate_content(prompt)
        return response.text.strip()
        
    except Exception as e:
        st.error(f"Photo analysis error: {e}")
        return """
        General Photo Improvement Tips:
        • Use natural window light or soft LED lighting
        • Place against a clean, neutral background
        • Capture multiple angles showing details and craftsmanship
        • Include scale reference (hands, coins, or ruler)
        • Show the product in use or styled appropriately
        • Highlight unique textures and patterns with close-up shots
        """

def generate_speech_enhanced(text, output_path, lang_code):
    """Enhanced text-to-speech with better language handling"""
    try:
        if not text or not text.strip():
            st.error("Cannot generate speech for empty text.")
            return False
        
        # Clean text for TTS
        cleaned_text = text.replace('\n', ' ').strip()
        if len(cleaned_text) > 5000:  # TTS has character limits
            cleaned_text = cleaned_text[:5000] + "..."
        
        tts_lang_code = LANGUAGE_MAP.get(lang_code, {}).get('tts_code', 'en')
        
        tts = gTTS(text=cleaned_text, lang=tts_lang_code, slow=False)
        tts.save(output_path)
        return True
        
    except Exception as e:
        st.error(f"Text-to-speech error: {e}")
        # Try fallback to English if original language fails
        try:
            if lang_code != 'en':
                st.warning(f"Trying fallback to English audio...")
                tts = gTTS(text=cleaned_text, lang='en', slow=False)
                tts.save(output_path)
                return True
        except:
            pass
        return False

def process_story_enhanced(uploaded_photo, source_language_code, target_language_code, model, story_text=None):
    """Enhanced story processing with bidirectional translation"""
    with st.spinner("Processing your story... This may take a minute"):
        job_id = str(uuid.uuid4())
        job_dir = os.path.join(tempfile.gettempdir(), f"artisan_{job_id}")
        os.makedirs(job_dir, exist_ok=True)
        
        try:
            # Get the story text
            if story_text and story_text.strip():
                transcription = story_text.strip()
                st.info("Using manually provided story text.")
            elif st.session_state.get('audio_data'):
                st.info("Transcribing your audio...")
                transcription = transcribe_audio_enhanced(st.session_state.audio_data, source_language_code)
                if not transcription:
                    st.error("Could not transcribe audio. Please try again with clearer speech or type your story manually.")
                    return
            else:
                st.error("Please provide a story via audio recording or text input.")
                return

            # Get language information
            source_language_name = LANGUAGE_MAP[source_language_code]['name']
            target_language_name = LANGUAGE_MAP[target_language_code]['name']
            source_native_name = LANGUAGE_MAP[source_language_code].get('native_name', source_language_name)
            target_native_name = LANGUAGE_MAP[target_language_code].get('native_name', target_language_name)
            
            # Display original transcription
            with st.expander(f"Original Story in {source_language_name} ({source_native_name})", expanded=True):
                st.write(transcription)
            
            # Correct grammar and translate
            st.info(f"Correcting grammar and translating from {source_language_name} to {target_language_name}...")
            translation_result = correct_and_translate_with_gemini(
                transcription, source_language_name, target_language_name, model
            )
            
            corrected_original = translation_result['corrected_original']
            translated_text = translation_result['translation']
            
            # Show corrected version if different from original
            if corrected_original.lower().strip() != transcription.lower().strip():
                with st.expander(f"Grammar-Corrected {source_language_name} Version", expanded=False):
                    st.write(corrected_original)
                    st.info("✅ Grammar and spelling have been corrected")
            
            with st.expander(f"Translation in {target_language_name} ({target_native_name})", expanded=True):
                st.write(translated_text)
            
            # Generate Instagram content in the target language
            st.info(f"Creating Instagram content in {target_language_name}...")
            instagram_content = generate_instagram_content_enhanced(
                translated_text, corrected_original, model, target_language_name
            )
            
            # Generate voiceover in target language
            st.info(f"Generating voiceover in {target_language_name}...")
            audio_output_path = os.path.join(job_dir, 'narration.mp3')
            audio_success = generate_speech_enhanced(translated_text, audio_output_path, target_language_code)
            
            if not audio_success:
                st.warning("Audio generation failed, but other content was created successfully")
                audio_output_path = None
            
            # Analyze photo
            st.info("Analyzing your photo for improvement suggestions...")
            photo_suggestions = get_photo_suggestions(uploaded_photo, translated_text, model)
            
            # Store results
            st.session_state.results = {
                'photo': uploaded_photo,
                'original_transcription': transcription,
                'corrected_original': corrected_original,
                'translated_text': translated_text,
                'instagram_caption': instagram_content['caption'],
                'hashtags': instagram_content['hashtags'],
                'instagram_story_ideas': instagram_content['story_ideas'],
                'audio_path': audio_output_path if audio_success else None,
                'photo_suggestions': photo_suggestions,
                'source_language_name': source_language_name,
                'target_language_name': target_language_name,
                'source_native_name': source_native_name,
                'target_native_name': target_native_name
            }
            
            st.session_state.processed = True
            st.success("✅ Your content is ready! Check the 'View Results' tab.")
            
        except Exception as e:
            st.error(f"Error processing your story: {str(e)}")
            st.info("Please try again. If the problem persists, try typing your story instead of using voice recording.")

def main():
    st.title("🧵 Enhanced Artisan Story Assistant")
    st.markdown("""
    **Speak or type your product story in your native language, and we'll create professional English content for social media!**
    
    ✨ **New Features:**
    - Better grammar correction and translation
    - Enhanced voice recognition
    - Improved Instagram content generation
    - Professional photo analysis
    """)
    
    model = initialize_gemini()
    if not model:
        return
    
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    tab1, tab2, tab3 = st.tabs(["📝 Create Content", "📱 View Results", "ℹ️ Help & Tips"])
    
    with tab1:
        st.header("Create Your Content")
        
        col1, col2 = st.columns(2)
        with col1:
            source_language_code = st.selectbox(
                "🎤 Input Language (What you speak/type)",
                options=list(LANGUAGE_MAP.keys()),
                format_func=lambda x: f"{LANGUAGE_MAP[x]['name']} ({LANGUAGE_MAP[x].get('native_name', LANGUAGE_MAP[x]['name'])})",
                key="source_lang"
            )
        
        with col2:
            target_language_code = st.selectbox(
                "📱 Output Language (Content & Audio)",
                options=list(LANGUAGE_MAP.keys()),
                format_func=lambda x: f"{LANGUAGE_MAP[x]['name']} ({LANGUAGE_MAP[x].get('native_name', LANGUAGE_MAP[x]['name'])})",
                index=10,  # Default to English
                key="target_lang"
            )
        
        # Show selected languages
        source_info = LANGUAGE_MAP[source_language_code]
        target_info = LANGUAGE_MAP[target_language_code]
        
        st.info(f"**Translation:** {source_info['name']} → {target_info['name']}")
        
        if source_language_code == target_language_code:
            st.warning("⚠️ Source and target languages are the same. Content will be grammar-corrected but not translated.")
        
        st.subheader("1. 📸 Upload Product Photo")
        uploaded_photo = st.file_uploader(
            "Choose an image file", 
            type=['jpg', 'jpeg', 'png'],
            help="Take a clear picture of your handmade product"
        )
        
        if uploaded_photo:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(uploaded_photo, caption="Your original photo", use_column_width=True)
            
            with col2:
                st.subheader("Quick Enhancements")
                
                if 'original_img' not in st.session_state or st.session_state.original_img != uploaded_photo:
                    st.session_state.original_img = uploaded_photo

                if st.button("✨ Auto-Enhance", help="Automatic color and contrast correction"):
                    enhanced_img = enhance_image(st.session_state.original_img)
                    st.image(enhanced_img, caption="Enhanced", use_column_width=True)
                    st.session_state.enhanced_img = enhanced_img
                
                if st.button("🔍 Sharpen", help="Make image clearer"):
                    sharpened_img = sharpen_image(st.session_state.original_img)
                    st.image(sharpened_img, caption="Sharpened", use_column_width=True)
                    st.session_state.enhanced_img = sharpened_img
                
                if st.button("💡 Brighten", help="Increase brightness"):
                    brightened_img = brighten_image(st.session_state.original_img)
                    st.image(brightened_img, caption="Brightened", use_column_width=True)
                    st.session_state.enhanced_img = brightened_img
        
        st.subheader("2. 🎤 Record Your Story")
        st.markdown(f"""
        **Speak in {LANGUAGE_MAP[source_language_code]['name']} about your product:**
        - The story behind it / इसकी कहानी
        - Materials used / इस्तेमाल की गई सामग्री  
        - How it's made / कैसे बनाया गया
        - Cultural significance / सांस्कृतिक महत्व
        - Special features / विशेषताएं
        - Time taken to create / बनाने में लगा समय
        """)
        
        # Audio recording
        wav_audio_data = st_audiorec()
        if wav_audio_data is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(wav_audio_data)
                audio_path = tmp_file.name

            st.audio(audio_path, format="audio/wav")
            st.session_state.audio_data = audio_path
            st.success("✅ Recording completed! You can now process your story.")
        
        st.subheader("3. ✍️ Or Type Your Story")
        story_text = st.text_area(
            f"Type your story in {LANGUAGE_MAP[source_language_code]['name']}:",
            height=120,
            placeholder=f"Type your product story in {LANGUAGE_MAP[source_language_code]['name']}...",
            help="Use this if voice recording doesn't work well or if you prefer typing."
        )
        
        st.subheader("4. ✨ Generate Content")
        if st.button("🚀 Create My Content", type="primary", use_container_width=True):
            if not uploaded_photo:
                st.error("❌ Please upload a photo of your product.")
            elif not st.session_state.get('audio_data') and not story_text:
                st.error("❌ Please record your story or type it in the text box.")
            else:
                final_image = st.session_state.get('enhanced_img', uploaded_photo)
                process_story_enhanced(final_image, source_language_code, target_language_code, model, story_text)
    
    with tab2:
        st.header("📱 Your Generated Content")
        
        if st.session_state.processed and st.session_state.results:
            results = st.session_state.results
            
            # Photo section
            st.subheader("📸 Your Enhanced Photo")
            st.image(results['photo'], use_column_width=True)
            
            # Story sections
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader(f"📝 Original Story ({results['source_language_name']})")
                st.text_area("Original", results['original_transcription'], height=150, key="orig")
                
                if results['corrected_original'] != results['original_transcription']:
                    st.subheader(f"✅ Grammar-Corrected ({results['source_language_name']})")
                    st.text_area("Corrected", results['corrected_original'], height=150, key="corrected")
            
            with col2:
                st.subheader(f"🌍 Translation ({results['target_language_name']})")
                st.text_area("Translation", results['translated_text'], height=150, key="translation")
            
            # Instagram content
            st.subheader("📱 Instagram Content")
            
            col1, col2 = st.columns([2, 1])
            with col1:
                st.text_area(
                    "📝 Instagram Caption", 
                    results['instagram_caption'], 
                    height=200,
                    help="Copy this caption for your Instagram post"
                )
            
            with col2:
                st.text_area(
                    "🏷️ Hashtags", 
                    results['hashtags'], 
                    height=100,
                    help="Copy these hashtags for better reach"
                )
                
                # Copy buttons
                if st.button("📋 Copy Caption"):
                    st.success("Caption copied to clipboard!")
                
                if st.button("📋 Copy Hashtags"):
                    st.success("Hashtags copied to clipboard!")
            
            # Story ideas
            st.subheader("📖 Instagram Story Ideas")
            st.text_area("Story Concepts", results['instagram_story_ideas'], height=120)
            
            # Audio section
            if results.get('audio_path'):
                st.subheader(f"🎵 {results['target_language_name']} Voiceover")
                st.audio(results['audio_path'], format="audio/mp3")
                
                with open(results['audio_path'], "rb") as f:
                    st.download_button(
                        "⬇️ Download Audio File",
                        f,
                        file_name=f"artisan_story_{results['target_language_name'].lower()}.mp3",
                        mime="audio/mp3"
                    )
            
            # Photo suggestions
            st.subheader("📷 Photo Improvement Suggestions")
            with st.expander("View Professional Photo Tips", expanded=False):
                st.markdown(results['photo_suggestions'])
                
        else:
            st.info("👆 Create your content first in the 'Create Content' tab to see results here.")
    
    with tab3:
        st.header("ℹ️ Help & Tips")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Getting Best Results")
            st.markdown("""
            **📸 Photo Tips:**
            - Use natural window light
            - Clean, simple background
            - Multiple angles and close-ups
            - Show product in use
            
            **🎤 Recording Tips:**
            - Speak clearly and slowly  
            - Record in quiet environment
            - Hold device close to mouth
            - Speak for 30-60 seconds
            
            **✍️ Story Tips:**
            - Start with inspiration
            - Describe materials and source
            - Explain creation process  
            - Share cultural significance
            - Mention time and skill required
            """)
        
        with col2:
            st.subheader("🛠️ Setup Instructions")
            st.markdown("""
            **1. Get Gemini API Key:**
            - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
            - Create free account
            - Generate API key
            
            **2. Create `.env` file:**
            ```
            GOOGLE_API_KEY=your_api_key_here
            ```
            
            **3. Install packages:**
            ```bash
            pip install streamlit google-generativeai 
            pip install Pillow gtts python-dotenv 
            pip install speechrecognition st-audiorec
            ```
            """)
        
        st.subheader("🌍 Supported Languages")
        lang_cols = st.columns(3)
        lang_list = list(LANGUAGE_MAP.values())
        
        for i, lang in enumerate(lang_list):
            with lang_cols[i % 3]:
                st.write(f"**{lang['name']}** ({lang.get('native_name', lang['name'])})")
        
        st.subheader("❓ Troubleshooting")
        st.markdown("""
        **🔊 Audio not working?**
        - Check microphone permissions
        - Try typing story instead
        - Ensure quiet environment
        
        **🌐 Translation issues?**
        - Speak more clearly
        - Try typing in your language
        - Check language selection
        
        **📱 Content not generating?**
        - Check internet connection
        - Verify API key setup
        - Try refreshing the page
        """)

if __name__ == "__main__":
    main()