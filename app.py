from flask import Flask, request, render_template
import pandas as pd
import pickle

application = Flask(__name__)
app = application

# Load trained pipeline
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

        try:

            # Take input
            company = request.form.get('company')
            car_model = request.form.get('car_model')
            year = int(request.form.get('year'))
            kms_driven = int(request.form.get('kms_driven'))
            fuel_type = request.form.get('fuel_type')

            # Input validation
            if year < 2005 or year > 2025:
                return render_template(
                    'home.html',
                    results="Enter year between 2005 and 2023"
                )

            if kms_driven < 0 or kms_driven > 200000:
                return render_template(
                    'home.html',
                    results="Enter KM Driven between 0 and 200000"
                )

            # Create dataframe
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

            print("Original Prediction:", results[0])

            # Check negative prediction
            if results[0] < 0:
                print("Model predicted NEGATIVE price")

            # Final safe prediction
            final_result = max(0, round(results[0], 2))

            return render_template(
                'home.html',
                results=final_result
            )

        except Exception as e:

            print(e)

            return render_template(
                'home.html',
                results="Something went wrong"
            )


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)