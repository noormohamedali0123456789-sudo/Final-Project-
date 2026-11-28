
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from  datasets import load_dataset
import pandas as pd
import joblib


def prepare_data(df):
     print(df["text"].apply(type).value_counts())
     df = df.dropna(subset=["label"])
     df = df.dropna(subset=["text"])
     df["text"] = df["text"].fillna("").astype(str)
     x = [str(item) for item in df["text"].tolist()]
     x = df["text"].astype(str).tolist()
     y= df["label"]
     print("NaN in y: ", y.isna().sum())
     print("Unique labels:", y.unique())
     print("Label types:", y.map(type).value_counts())
     
     
     x_train, x_test, y_train, y_test = train_test_split(
     x, y, test_size= 0.2, 
     random_state = 42,
      stratify=y
                )
     x_train = [str(t) for t in x_train]
     x_test = [str(t) for t in x_test]
     x_train = embedding_model.encode(x_train, show_progress_bar= True)
     x_test = embedding_model.encode(x_test, show_progress_bar= True)

     return x_train, x_test, y_train, y_test



def main():

    df = pd.read_parquet("Files/merged_dataset.parquet")#read file
    print ("Missing labels:", df["label"].isna().sum())
    print(df[df["label"].isna()].head())


    print(df.head())#read top of columns
    

    print(df.columns)#determine columns
    print(df.shape)#determine the shape
    print(df.info())
    print(df.tail())

    print(df["label"].value_counts())# determine the labels 0 means safe, 1 means unsafe
    print(df.groupby("label") ["text"].head(5))
    
    clean_data(df)
    x_train, x_test, y_train,y_test= prepare_data(df)


    model = train_model(x_train, y_train)
    accuracy =  evaluate_model(model, x_test, y_test)
    print("Accuracy:",accuracy)
    joblib.dump(model, "prompt_gaurd_model.pkl")

    prompt = input("please enter your prompt: ")
    prompt_vector = embedding_model.encode([prompt])
    prompt_predict = model.predict(prompt_vector)
    print("Probabilities:", model.predict_proba(prompt_vector))
    print("Classes:", model.classes_)
   
    print("Predicted: ", prompt_predict[0])
    print(prompt_predict)
    if prompt_predict[0] == 1:
         print("Unsafe")
    else:
         print ("Safe")
    print(df["text"].iloc[0])
   




def clean_data(df):

        print(df.isnull().sum())

        print(df.dtypes)
        print(df.tail())
    
        print(df["text"].duplicated().sum())



def train_model(x_train, y_train):# This define function  to train the model on all things that made in prepare data function
     model = LogisticRegression()
     model.fit(x_train, y_train)
     return model

def evaluate_model(model, x_test, y_test):
     predictions = model.predict(x_test)
     print(confusion_matrix(y_test, predictions))
     accuracy =  accuracy_score(y_test, predictions)
     return accuracy



if __name__ == "__main__":
     main()