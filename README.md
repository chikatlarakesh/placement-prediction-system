# Placement Prediction App

Streamlit app to predict student placements using a RandomForest model.

Run locally:
- Activate venv (if using): `source venv/bin/activate`
- Install dependencies: `pip install -r requirements.txt`
- If model is missing: run `python app.py` to produce final_placement_model.pkl
- Run the app: `streamlit run streamlit_app.py`

Files:
- app.py         : Training script that creates `final_placement_model.pkl`
- streamlit_app.py : Streamlit frontend
- final_placement_model.pkl : Trained model (may be large)
- placement_dataset.csv     : Training dataset
