from flask import Flask, render_template, request
import joblib
import numpy as np 
import pandas as pd 

#====================================
# 1. CREATION DE L'APPLICATION FLASK
#====================================
app = Flask(__name__)

#===================================
# 2. CHARGEMENT DU MODELE SAUVEGARDE
#===================================
bundle=joblib.load("model_artifacts/students_risk_model.joblib")
model=bundle["model"]
scaler_cluster=bundle["scaler_cluster"]
kmeans=bundle["kmeans"]
features_model=bundle["features_model"]
medians=bundle["medians"]
metrics=bundle["metrics"]
features_cluster=bundle["features_cluster"]

#======================================
# 3. FONCTIONS UTILITAIRES
#======================================

def to_float(value, default):
	try:
		if value is None or str(value).strip() == "":
			return float(default)
		return float(value)
	except ValueError:
		return float(default)

def decision_pedagogique(risque):
    if risque >= 0.75:
        return "Suivi urgent + tutorat obligatoire"
    elif risque >= 0.50:
        return "Alerte pedagogique + entretien"
    elif risque >= 0.30:
        return "Surveillance legere"
    else:
        return "Aucune action urgente"

def niveau_risque(risque):
	if risque >= 0.75:
		return "Très élevé"
	elif risque >= 0.50:
		return "Elevé"
	elif risque >= 0.30:
		return "Moyen"
	else:
		return "Faible"

def preparer_donnees(form):
	age=to_float(form.get("age"), medians["age"])
	presence=to_float(form.get("presence"), medians["presence"])
	tp=to_float(form.get("tp"), medians["tp"])
	interrogation=to_float(form.get("interrogation"), medians["interrogation"])
	mi_session=to_float(form.get("mi_session"), medians["mi_session"])
	retards=to_float(form.get("retards"), medians["retards"])
	participation=to_float(form.get("participation"), medians["participation"])
	connexion_plateforme=to_float(form.get("connexion_plateforme"), 
		medians["connexion_plateforme"])
	age=np.clip(age, 16, 80)
	presence=np.clip(presence, 0, 100)
	tp=np.clip(tp, 0, 20)
	interrogation=np.clip(interrogation, 0, 20)
	mi_session=np.clip(mi_session, 0, 20)
	retards=max(0, retards)
	participation=np.clip(participation, 0, 100)
	connexion_plateforme=max(0, connexion_plateforme)
	moyenne_continue =(tp + interrogation + mi_session) / 3
	engagement_global = 0.5 * presence + 0.3 * participation + 0.2 * connexion_plateforme
	absence_risque = 1 if presence < 50 else 0
	note_faible = 1 if moyenne_continue < 8 else 0 
	cluster_input = pd.DataFrame(
		[{
			'presence':presence,
			 'moyenne_continue':moyenne_continue, 
			 'retards':retards, 
			 'participation':participation, 
			 'connexion_plateforme':connexion_plateforme,
		}]
		)[features_cluster]
	scaler_clusted = scaler_cluster.transform(cluster_input)
	cluster=int(kmeans.predict(scaler_clusted)[0])
	data = {
		"age":age,
		"presence":presence,
		"tp":tp,
		"interrogation":interrogation,
		"mi_session":mi_session,
		"retards":retards,
		"participation":participation,
		"connexion_plateforme":connexion_plateforme,
		"moyenne_continue":moyenne_continue,
		"engagement_global":engagement_global,
		"absence_risque":absence_risque,
		"note_faible":note_faible,
		"cluster":cluster
	}
	X_new = pd.DataFrame([data])[features_model]
	return X_new, data

#========================================
# 4. ROUTE PRINCIPALE
#========================================
@app.route("/")
def index():
	return render_template("index.html", metrics=metrics)

#==============================
# 5. ROUTE DE PREDICTION
#==============================
@app.route("/predict", methods=["POST"])
def predict():
	X_new, data = preparer_donnees(request.form)
	proba_reussite= float(model.predict_proba(X_new)[0][1])
	risque_echec = 1 - proba_reussite
	prediction = "Réussite probable" if proba_reussite >= 0.5 else "Echec probable"
	decision= decision_pedagogique(risque_echec)
	niveau =niveau_risque(risque_echec)
	return render_template(
		"result.html",
		proba_reussite=round(proba_reussite * 100, 2),
		risque_echec=round(risque_echec * 100, 2),
		prediction =prediction,
		decision=decision,
		niveau=niveau,
		data=data
		)
#===========================
# 6. LANCEMENT DU SERVEUR
#===========================
if __name__ =="__main__":
	app.run(debug=True)

