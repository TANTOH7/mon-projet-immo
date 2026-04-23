import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Configuration de la page 
st.set_page_config(page_title="ImmoPredict Yaounde", page_icon="🏠")

st.title("🏠 Estimateur Immobilier ")
st.write("Cette application utilise la **Regression Multiple** pour estimer les prix.")

# COLLECTE (Donnees d entrainement)
data = {
    'surface': [25, 40, 60, 80, 100, 120, 150, 30, 50, 200],
    'standing': [3, 4, 6, 6, 8, 8, 9, 3, 5, 10],
    'prix_loyer': [45000, 70000, 110000, 150000, 220000, 260000, 350000, 55000, 95000, 500000]
}
df = pd.DataFrame(data)

# Entrainement du modele en arriere plan
X = df[['surface', 'standing']]
y = df['prix_loyer']
modele = LinearRegression().fit(X, y)

# INTERFACE UTILISATEUR 
st.sidebar.header("Parametres du logement")
surface = st.sidebar.slider("Surface (m²)", 15, 300, 50)
standing = st.sidebar.select_slider("Standing du quartier", options=list(range(1, 11)), value=5)

#  RESULTAT 
if st.button("Estimer le loyer"):
    prediction = modele.predict([[surface, standing]])
    st.success(f"Le loyer estime est de : **{prediction[0]:,.0f} FCFA**")
    
    # Petit bonus pour la creativite : comparer avec la moyenne
    moyenne = df['prix_loyer'].mean()
    st.info(f"Pour information, le loyer moyen dans notre base est de {moyenne:,.0f} FCFA")

# Affichage des donnees (Optionnel pour la transparence)
if st.checkbox("Voir les donnees d entrainement"):
    st.write(df)