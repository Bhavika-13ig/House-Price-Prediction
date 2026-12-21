# House-Price-Prediction
House Price Prediction Web App Using Python & Linear Regression

A web application built in Python that estimates the price of a residential property from its details. It trains a Linear Regression model on a housing dataset and shows the results through a simple web interface with charts.

## Features

- **Home:** overview of the project
- **Dashboard:** charts showing the top 5 locations and the BHK distribution
- **Predict:** enter property details and get an instant predicted price, with a Price vs. Sqft chart
- **About:** purpose, benefits and technologies used

## Inputs used for prediction

Location, square feet, BHK, washrooms, balconies, floor, area type (built-up / carpet / plot) and property type (home / apartment / farmhouse).

## How it works

1. Loads `housing_data.csv` with Pandas and cleans it.
2. One-hot encodes the categorical columns (location, area type, property type).
3. Trains a Linear Regression model using a scikit-learn pipeline.
4. Serves the pages with Python's built-in `http.server`.
5. Draws the charts with Matplotlib and embeds them in the pages.

## Tech stack

Python, Pandas, Scikit-learn, Matplotlib, HTML/CSS

## Screenshots

![Dashboard](dashboard.png)

# House Price Prediction

A web application built in Python that estimates the price of a residential property from its details. It trains a Linear Regression model on a housing dataset and shows the results through a simple web interface with charts.

## Features

- **Home:** overview of the project
- **Dashboard:** charts showing the top 5 locations and the BHK distribution
- **Predict:** enter property details and get an instant predicted price, with a Price vs. Sqft chart
- **About:** purpose, benefits and technologies used

## Inputs used for prediction

Location, square feet, BHK, washrooms, balconies, floor, area type (built-up / carpet / plot) and property type (home / apartment / farmhouse).

## How it works

1. Loads `housing_data.csv` with Pandas and cleans it.
2. One-hot encodes the categorical columns (location, area type, property type).
3. Trains a Linear Regression model using a scikit-learn pipeline.
4. Serves the pages with Python's built-in `http.server`.
5. Draws the charts with Matplotlib and embeds them in the pages.

## Tech stack

Python, Pandas, Scikit-learn, Matplotlib, HTML/CSS

## Screenshots

![Dashboard](dashboard.png)

![Predict](predict.png)

## How to run

1. Download or clone this repository.
2. Install the libraries: `pip install pandas matplotlib scikit-learn`
3. Run the app: `python app.py 8080`
4. Open `http://localhost:8080` in your browser.

`housing_data.csv` must be in the same folder as `app.py`.

## Author

Bhavika Gaikar

![Predict](predict.png)

## How to run

1. Download or clone this repository.
2. Install the libraries: `pip install pandas matplotlib scikit-learn`
3. Run the app: `python app.py 8080`
4. Open `http://localhost:8080` in your browser.

`housing_data.csv` must be in the same folder as `app.py`.

## Author

Bhavika Gaikar
