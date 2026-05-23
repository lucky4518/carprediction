from flask import Flask, request, render_template
import pandas as pd
import pickle

application = Flask(__name__)
app = application

# Load trained pipeline model
model = pickle.load(open('LinearRegression.pkl', 'rb'))


class PredictPipeline:
    def predict(self, features):

        prediction = model.predict(features)

        return prediction


# Home Page
@app.route('/')
def index():
    return render_template('index.html')


# Prediction Route
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'GET':
        return render_template('home.html')

    else:

        # Take input directly
        company = request.form.get('company')
        car_model = request.form.get('car_model')
        year = int(request.form.get('year'))
        kms_driven = int(request.form.get('kms_driven'))
        fuel_type = request.form.get('fuel_type')

        # Create DataFrame
        pred_df = pd.DataFrame({
            'company': [company],
            'name': [car_model],
            'year': [year],
            'kms_driven': [kms_driven],
            'fuel_type': [fuel_type]
        })

        print(pred_df)

        # Prediction
        predict_pipeline = PredictPipeline()
        results = predict_pipeline.predict(pred_df)

        return render_template(
            'home.html',
            results=round(max(0,results[0], 2))
        )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)