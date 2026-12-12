"""
Ejercicio 3: Mini App Multimodal (Versión 100% Gratuita)
Sube una imagen, Gemini la describe (Visión),
y Groq genera un poema basado en esa descripción.
"""

import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
from groq import Groq
from PIL import Image

# Cargar las API keys desde el archivo .env
load_dotenv()

# Configurar la página de Streamlit
st.set_page_config(
    page_title="Análisis Multimodal",
    page_icon="🎨",
    layout="wide"
)

# Título de la app
st.title("🎨 Análisis Multimodal de Imágenes")
st.markdown(
    "Sube una imagen y deja que la IA la describa "
    "y cree un poema inspirado en ella. "
    "Este ejercicio demuestra el *encadenamiento de APIs*."
)

# ==========================================
# FUNCIONES DE LÓGICA
# ==========================================

def describe_image_with_gemini(image_file):
    """
    Envía la imagen a Google Gemini y pide una descripción.

    ¿Para qué sirve?
    Gemini 3.5 Flash es un modelo multimodal: puede "ver" imágenes.
    La librería de Google maneja la imagen directamente, sin necesidad
    de convertirla manualmente a base64.
    """
    try:
        # Configuramos el cliente de Gemini
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        
        # Usamos gemini-3.5-flash por su excelente balance de visión y capa gratuita
        model = genai.GenerativeModel("gemini-3.5-flash")

        # Generamos el contenido pasando el prompt de texto Y el objeto imagen
        response = model.generate_content([
            "Describe esta imagen en detalle. Menciona los elementos principales, "
            "colores, atmósfera, texturas y las emociones que transmite. Sé muy descriptivo.",
            image_file
        ])

        return response.text

    except Exception as e:
        st.error(f"❌ Error con Gemini (Visión): {e}")
        return None


def generate_poem_with_groq(description):
    """
    Envía la descripción a Groq y pide un poema.

    ¿Para qué sirve?
    Este es el núcleo del ejercicio: el texto que generó la API de visión (Gemini)
    se convierte en el prompt de entrada para una API de texto (Groq).
    Este patrón se llama "Encadenamiento" (Chaining) y es la base de los Agentes de IA.
    """
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b", # Modelo potente y gratuito en Groq
            messages=[
                {
                    "role": "system",
                    "content": "Eres un poeta galardonado. Tu tarea es crear poemas originales y evocadores basados en descripciones visuales."
                },
                {
                    "role": "user",
                    "content": (
                        "Basándote en la siguiente descripción de una imagen, crea un poema original "
                        "de 4 a 6 estrofas. El poema debe capturar la esencia, los colores y las emociones "
                        "descritas. No menciones que es una descripción de una IA, solo escribe el poema.\n\n"
                        f"Descripción de la imagen:\n{description}\n\n"
                        "Escribe el poema ahora:"
                    )
                }
            ],
            max_tokens=500,
            temperature=0.8 # Un poco más de creatividad para el poema
        )

        return response.choices[0].message.content

    except Exception as e:
        st.error(f"❌ Error con Groq (Poema): {e}")
        return None


# ==========================================
# INTERFAZ DE USUARIO
# ==========================================

st.markdown("### 📷 Sube una imagen")
uploaded_file = st.file_uploader(
    "Elige una imagen (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Sube cualquier imagen que quieras analizar. Se recomienda que tenga elementos visuales claros."
)

if uploaded_file is not None:
    # Mostrar la imagen que subió el usuario
    image = Image.open(uploaded_file)
    st.image(
        image,
        caption="Imagen subida para análisis",
        use_container_width=True
    )

    # Botón para iniciar el flujo en cadena
    if st.button(
        "🎨 Analizar imagen y crear poema",
        type="primary",
        use_container_width=True
    ):
        
        # PASO A: Gemini describe la imagen
        with st.spinner("🔍 Paso 1: Analizando imagen con Google Gemini..."):
            description = describe_image_with_gemini(image)

        if description:
            # Mostramos el resultado intermedio (la salida de la API 1)
            st.markdown("#### 📝 Descripción generada por Gemini:")
            st.info(description)

            # PASO B: Groq genera el poema usando la descripción como entrada
            with st.spinner("✨ Paso 2: Generando poema con Groq..."):
                poem = generate_poem_with_groq(description)

            if poem:
                st.markdown("---")
                st.markdown("### 🎭 Poema generado por Groq:")
                st.success(poem)

                # Funcionalidad extra: Descargar el resultado
                st.download_button(
                    label="📥 Descargar análisis completo",
                    data=f"DESCRIPCIÓN DE LA IMAGEN:\n{description}\n\n---\n\nPOEMA GENERADO:\n{poem}",
                    file_name="analisis_multimodal.txt",
                    mime="text/plain"
                )

# Ideas para probar
st.markdown("---")
st.markdown("### 💡 Ideas de imágenes para probar:")
st.markdown("""
- 🌲 Una foto de un paisaje natural (bosque, playa, montaña al atardecer).
- 🎨 Una imagen artística, pintura o fotografía abstracta.
- 🐈 Una foto de tu mascota en una situación graciosa o tierna.
- 🏙️ Arquitectura urbana, calles lluviosas o ciudades futuristas.
- 🍜 Comida con colores vibrantes o naturaleza muerta.
""")

st.markdown(
    """
    <div style='text-align: center; color: #888; margin-top: 40px;'>
        <p>💡 <strong>Concepto clave aprendido:</strong> Encadenamiento de APIs (Chaining).</p>
        <p>La salida de texto de un modelo multimodal se convirtió en el prompt de entrada de un modelo de lenguaje.</p>
    </div>
    """,
    unsafe_allow_html=True
)  