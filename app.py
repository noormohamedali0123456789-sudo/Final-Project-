import os 
import joblib

import streamlit as st
from project import prepare_data, train_model, evaluate_model
import pandas as pd
from sentence_transformers import SentenceTransformer
from project import prepare_data, train_model
model_path = "prompt_gaurd.pkl"
Data_path= "Files/merged_dataset.parquet"
@st.cache_resource
def load_embedding_model():
  return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embedding_model = load_embedding_model()    
@st.cache_resource
def load_model():
  model_path= "prompt_gaurd_model.pkl"

   
  if os.path.exists(model_path):
       return joblib.load(model_path)
  df = pd.read_parquet(Data_path)
  
  x_train,x_test, y_train, y_test = prepare_data(df)
  model = train_model(x_train, y_train)
  joblib.dump(model, model_path)
  return model
model = load_model()
   
st.title("Prompt Guard")
st.write("""Description 

This project analyzes all prompts taken from the user. Prompts can be safe or unsafe. 
This is very useful to classify all prompts that can be useless and that can take all personal information from the program, and it threatens the privacy of persons.
""")

txt = st.text_area("please enter your prompt")
if st.button("Analyze my prompt"):
  if not txt.strip():
    st.warning("please enter a prompt first.")
  else:
    prompt_vector = embedding_model.encode(
      [txt],
      convert_to_numpy= True
    )
  
  prediction = model.predict(prompt_vector)
  st.write("Prediction", prediction)
  if prediction[0] == 1 :
    st.error("Unsafe Prompt")
  else:
    st.success("Safe Prompt")

