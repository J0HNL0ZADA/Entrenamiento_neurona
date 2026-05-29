import tkinter as tk
from tkinter import ttk
import requests
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# ============================================================
# interfaz.py - Interfaz simple del predictor Pokemon
# ============================================================

# ── Cargar y entrenar el modelo ──────────────────────────────
def cargar_y_entrenar():
    df = pd.read_csv("dataset_pokemon.csv")

    le_tipo = LabelEncoder()
    le_resultado = LabelEncoder()

    todos_los_tipos = pd.concat([df["tipo_atacante"], df["tipo_defensor"]])
    le_tipo.fit(todos_los_tipos)

    df["tipo_atacante_enc"] = le_tipo.transform(df["tipo_atacante"])
    df["tipo_defensor_enc"] = le_tipo.transform(df["tipo_defensor"])
    df["resultado_enc"]     = le_resultado.fit_transform(df["resultado"])

    X = df[["tipo_atacante_enc", "tipo_defensor_enc"]]
    y = df["resultado_enc"]

    scaler = StandardScaler()
    X_escalado = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_escalado, y, test_size=0.1, random_state=42
    )

    perceptron = MLPClassifier(
        hidden_layer_sizes=(8, 4),
        max_iter=2000,
        random_state=42
    )
    perceptron.fit(X_train, y_train)

    return perceptron, scaler, le_tipo, le_resultado


# ── Obtener tipo del pokemon desde la API ────────────────────
def obtener_tipo(nombre_pokemon):
    try:
        url = f"https://pokeapi.co/api/v2/pokemon/{nombre_pokemon.lower()}"
        datos = requests.get(url).json()
        return datos["types"][0]["type"]["name"]
    except:
        return None


# ── Funcion de prediccion ─────────────────────────────────────
def predecir():
    nombre_a = combo_atacante.get()
    nombre_b = combo_defensor.get()

    # Validaciones
    if not nombre_a or not nombre_b:
        lbl_resultado.config(text="Selecciona dos Pokemon", fg="#ff4444")
        return
    if nombre_a == nombre_b:
        lbl_resultado.config(text="Selecciona Pokemon diferentes", fg="#ff4444")
        return

    # Obtener tipos desde la API
    lbl_resultado.config(text="Consultando API...", fg="white")
    ventana.update()

    tipo_a = obtener_tipo(nombre_a)
    tipo_b = obtener_tipo(nombre_b)

    if not tipo_a or not tipo_b:
        lbl_resultado.config(text="Error al obtener tipos", fg="#ff4444")
        return

    # Mostrar tipos detectados
    lbl_tipo_a.config(text=f"Tipo: {tipo_a.upper()}")
    lbl_tipo_b.config(text=f"Tipo: {tipo_b.upper()}")

    # Verificar que los tipos existen en el modelo
    if tipo_a not in le_tipo.classes_ or tipo_b not in le_tipo.classes_:
        lbl_resultado.config(text="Tipo no reconocido por el modelo", fg="#ff4444")
        return

    # Codificar y predecir
    enc_a = le_tipo.transform([tipo_a])[0]
    enc_b = le_tipo.transform([tipo_b])[0]

    nuevo = pd.DataFrame([[enc_a, enc_b]],
                         columns=["tipo_atacante_enc", "tipo_defensor_enc"])
    nuevo_escalado = scaler.transform(nuevo)

    pred_enc = perceptron.predict(nuevo_escalado)
    pred     = le_resultado.inverse_transform(pred_enc)[0]

    # Mostrar resultado con color
    colores  = {"gana": "#00e5ff", "pierde": "#ff4444", "nulo": "#aaaaaa"}
    mensajes = {
        "gana":   f"¡{nombre_a.upper()} GANA!",
        "pierde": f"¡{nombre_a.upper()} PIERDE!",
        "nulo":   "COMBATE NEUTRAL"
    }
    lbl_resultado.config(text=mensajes[pred], fg=colores[pred])


# ── Lista de Pokemon disponibles ─────────────────────────────
POKEMONS = [
    "bulbasaur", "charmander", "squirtle", "pikachu",
    "geodude", "pidgey", "gastly", "machop", "psyduck",
    "growlithe", "abra", "ponyta", "slowpoke", "magnemite",
    "onix", "koffing", "rhyhorn", "horsea", "scyther",
    "electabuzz", "magmar", "gyarados", "lapras", "eevee",
    "vaporeon", "jolteon", "flareon", "dragonite", "mewtwo"
]

# ── Entrenar modelo al iniciar ────────────────────────────────
print("Entrenando modelo...")
perceptron, scaler, le_tipo, le_resultado = cargar_y_entrenar()
print("Modelo listo")

# ── Construir la ventana ──────────────────────────────────────
ventana = tk.Tk()
ventana.title("Predictor de Combate Pokemon")
ventana.geometry("400x350")
ventana.configure(bg="#1a1a2e")
ventana.resizable(False, False)

# Titulo
tk.Label(ventana, text="⚔ Predictor Pokemon",
         font=("Arial", 16, "bold"),
         bg="#1a1a2e", fg="white").pack(pady=10)

# Frame atacante
frame_a = tk.Frame(ventana, bg="#1a1a2e")
frame_a.pack(pady=5)
tk.Label(frame_a, text="Pokemon Atacante:",
         bg="#1a1a2e", fg="white",
         font=("Arial", 10)).grid(row=0, column=0, padx=10)
combo_atacante = ttk.Combobox(frame_a, values=POKEMONS, width=15, state="readonly")
combo_atacante.grid(row=0, column=1)
lbl_tipo_a = tk.Label(frame_a, text="Tipo: ---",
                      bg="#1a1a2e", fg="#aaaaaa",
                      font=("Arial", 9))
lbl_tipo_a.grid(row=1, column=1, pady=2)

# Frame defensor
frame_b = tk.Frame(ventana, bg="#1a1a2e")
frame_b.pack(pady=5)
tk.Label(frame_b, text="Pokemon Defensor:",
         bg="#1a1a2e", fg="white",
         font=("Arial", 10)).grid(row=0, column=0, padx=10)
combo_defensor = ttk.Combobox(frame_b, values=POKEMONS, width=15, state="readonly")
combo_defensor.grid(row=0, column=1)
lbl_tipo_b = tk.Label(frame_b, text="Tipo: ---",
                      bg="#1a1a2e", fg="#aaaaaa",
                      font=("Arial", 9))
lbl_tipo_b.grid(row=1, column=1, pady=2)

# Boton predecir
tk.Button(ventana, text="⚡ PREDECIR RESULTADO",
          command=predecir,
          bg="#00e5ff", fg="#1a1a2e",
          font=("Arial", 11, "bold"),
          padx=10, pady=5,
          cursor="hand2").pack(pady=15)

# Resultado
lbl_resultado = tk.Label(ventana, text="Selecciona dos Pokemon y presiona predecir",
                         font=("Arial", 13, "bold"),
                         bg="#1a1a2e", fg="white",
                         wraplength=350)
lbl_resultado.pack(pady=10)

# Iniciar ventana
ventana.mainloop()