"""Vehicle CO2 predictor. Run: python -m streamlit run app.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

MODEL_PATH = Path(__file__).resolve().with_name('CO2_Prediction_Models.joblib')
MODEL_ORDER = ['Linear Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting']
FUEL_NAMES = {'X': 'Regular gasoline', 'Z': 'Premium gasoline', 'D': 'Diesel',
              'E': 'Ethanol (E85)', 'N': 'Natural gas'}
TRANSMISSION_NAMES = {'A': 'Automatic', 'AM': 'Automated manual',
                      'AS': 'Automatic with select shift', 'AV': 'Continuously variable', 'M': 'Manual'}
COLORS = {'A': '#4472C4', 'B': '#2CA58D'}
TEST_RESULTS = [
    ('A', 'Linear Regression', 18.783745, 25.659911, .797802),
    ('A', 'Decision Tree', 15.731663, 23.462596, .830949),
    ('A', 'Random Forest', 14.839838, 22.001796, .851344),
    ('A', 'Gradient Boosting', 15.053410, 21.889473, .852858),
    ('B', 'Linear Regression', 2.077119, 3.779094, .995614),
    ('B', 'Decision Tree', 1.485417, 4.531834, .993693),
    ('B', 'Random Forest', 1.117614, 2.447280, .998161),
    ('B', 'Gradient Boosting', 1.600004, 3.022897, .997194),
]


@st.cache_resource
def load_bundle(path, modified_time):
    # Only load the trusted model file supplied by the application owner.
    # Never load arbitrary model uploads from website visitors.
    return joblib.load(path)


def prepare_vehicle(raw, include_consumption):
    """Reproduce the original feature engineering; no model fitting."""
    vehicle = dict(raw)
    engine, cylinders = vehicle['Engine size (L)'], vehicle['Cylinders']
    if not np.isfinite(engine) or engine <= 0 or cylinders <= 0 or vehicle['Model year'] <= 0:
        raise ValueError('Vehicle year, engine size and cylinder count must be positive.')
    vehicle['Engine size per cylinder'] = engine / cylinders
    if include_consumption:
        city = vehicle['City (L/100 km)']
        highway = vehicle['Highway (L/100 km)']
        combined = vehicle['Combined (L/100 km)']
        if not np.all(np.isfinite([city, highway, combined])) or min(city, highway, combined) <= 0:
            raise ValueError('All fuel consumption values must be positive and finite.')
        vehicle['Consumption difference'] = city - highway
        vehicle['Consumption ratio'] = city / highway
    return vehicle


def validate_ranges(vehicle, bundle, include_consumption):
    reference = 'B' if include_consumption else 'A'
    warnings = []
    for name, limits in bundle['numerical_ranges'][reference].items():
        if not limits['min'] <= vehicle[name] <= limits['max']:
            warnings.append(f"{name}: {vehicle[name]:g} is outside the training range "
                            f"({limits['min']:g}–{limits['max']:g}).")
    count = bundle['fuel_counts'].get(vehicle['Fuel type'], 0)
    if count < 30:
        warnings.append(f'Selected fuel type has only {count} training observations.')
    if include_consumption:
        city, highway, combined = (vehicle[k] for k in ['City (L/100 km)', 'Highway (L/100 km)', 'Combined (L/100 km)'])
        if not min(city, highway) <= combined <= max(city, highway):
            warnings.append('Combined consumption is outside the city–highway range.')
    return warnings


def predict_all(vehicle, bundle, include_consumption):
    data = pd.DataFrame([vehicle])
    records = []
    for exp in (['A', 'B'] if include_consumption else ['A']):
        features = data[bundle['feature_columns'][exp]]
        for model_name in MODEL_ORDER:
            value = float(bundle['models'][exp][model_name].predict(features)[0])
            if not np.isfinite(value):
                raise ValueError(f'{model_name}, Experiment {exp}: non-finite prediction.')
            records.append({'Experiment': exp, 'Model': model_name, 'Predicted CO2 (g/km)': value})
    return pd.DataFrame(records)


def dropdown(bundle, column, label, default, names=None):
    options = bundle['category_options'][column]
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index,
                        format_func=lambda x: (f'{names.get(x, x)} ({x})' if names else str(x)))


def show_predictions(results, bundle, include_consumption):
    st.subheader('Predicted CO₂ emissions')
    exps = ['A', 'B'] if include_consumption else ['A']
    cols = st.columns(len(exps))
    for col, exp in zip(cols, exps):
        name = bundle['primary_models'][exp]
        value = results.loc[(results.Experiment == exp) & (results.Model == name), 'Predicted CO2 (g/km)'].iloc[0]
        col.metric(f'Experiment {exp} · {name}', f'{value:.2f} g/km')
    st.caption('Featured models were selected using cross-validation RMSE, before independent testing.')
    if (results['Predicted CO2 (g/km)'] < 0).any():
        st.warning('A negative emission prediction is physically implausible and should not be used.')
    table = results.pivot(index='Model', columns='Experiment', values='Predicted CO2 (g/km)').reindex(index=MODEL_ORDER, columns=exps)
    table.columns = [f'Experiment {exp} (g/km)' for exp in exps]
    st.dataframe(table.round(2), use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    table.plot(kind='bar', ax=ax, color=[COLORS[exp] for exp in exps], width=.72)
    ax.set_ylabel('Predicted CO₂ (g/km)')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=0, labelsize=9)
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    vals = table.to_numpy()
    ax.set_ylim(min(0, vals.min() * 1.25), max(1, vals.max() * 1.25))
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.download_button('Download predictions (CSV)', results.to_csv(index=False).encode('utf-8'),
                       'vehicle_co2_predictions.csv', 'text/csv')
    st.caption('Estimates only, not certified measurements or prediction intervals. Agreement between models does not establish accuracy.')


def main():
    st.set_page_config(page_title='Vehicle CO₂ Predictor', page_icon='🚗', layout='wide')
    st.title('Vehicle CO₂ Emission Predictor')
    st.caption('Machine learning demonstration · Canadian vehicle ratings, model years 2015–2024')
    if not MODEL_PATH.is_file():
        st.error('Place CO2_Prediction_Models.joblib in the same folder as app.py, then reload this page.')
        st.stop()
    try:
        bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as error:
        st.error(f'Model loading failed: {error}')
        st.stop()
    versions = bundle.get('library_versions', {})
    current = {'scikit-learn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__, 'joblib': joblib.__version__}
    mismatches = [f'{name}: saved {versions[name]}, current {version}' for name, version in current.items() if name in versions and versions[name] != version]
    if mismatches:
        st.warning('Dependency versions differ from the saved training environment. Recreate the original environment before relying on predictions. ' + '; '.join(mismatches))
    if 'scikit-learn' in versions and versions['scikit-learn'] != sklearn.__version__:
        st.stop()
    with st.sidebar:
        st.header('Prediction scenarios')
        st.write('**A:** vehicle specifications only.\n\n**B:** specifications and fuel consumption.')
        st.caption('Four regression algorithms per scenario. No retraining is performed.')
        st.caption('Natural gas is not validated on test observations. Electric vehicles are outside the scope of these models.')
    predict_tab, research_tab = st.tabs(['Vehicle prediction', 'Model performance & limitations'])
    with predict_tab:
        st.subheader('Enter vehicle specifications')
        include = st.checkbox('Include fuel consumption (Experiment B)', value=True)
        with st.form('vehicle_form'):
            a, b = st.columns(2)
            with a:
                year = st.number_input('Model year', min_value=1900, max_value=2100, value=2024, step=1)
                make = dropdown(bundle, 'Make', 'Manufacturer', 'Toyota')
                vehicle_class = dropdown(bundle, 'Vehicle class', 'Vehicle class', 'Compact')
                engine = st.number_input('Engine size (L)', min_value=.1, max_value=30.0, value=2.0, step=.1)
            with b:
                cylinders = dropdown(bundle, 'Cylinders', 'Cylinders', 4)
                fuel = dropdown(bundle, 'Fuel type', 'Fuel type', 'X', FUEL_NAMES)
                transmission = dropdown(bundle, 'Transmission type', 'Transmission type', 'AS', TRANSMISSION_NAMES)
                speeds = dropdown(bundle, 'Transmission speeds', 'Transmission speeds', '8')
            raw = {'Model year': int(year), 'Make': make, 'Vehicle class': vehicle_class,
                   'Engine size (L)': float(engine), 'Cylinders': int(cylinders), 'Fuel type': fuel,
                   'Transmission type': transmission, 'Transmission speeds': speeds}
            if include:
                st.markdown('**Fuel consumption (L/100 km)**')
                c1, c2, c3 = st.columns(3)
                raw['City (L/100 km)'] = c1.number_input('City', min_value=.1, value=8.0, step=.1)
                raw['Highway (L/100 km)'] = c2.number_input('Highway', min_value=.1, value=6.0, step=.1)
                raw['Combined (L/100 km)'] = c3.number_input('Combined', min_value=.1, value=7.1, step=.1)
            submit = st.form_submit_button('Predict CO₂ emissions', type='primary')
        if submit:
            st.session_state.pop('prediction_output', None)
            try:
                vehicle = prepare_vehicle(raw, include)
                warnings = validate_ranges(vehicle, bundle, include)
                results = predict_all(vehicle, bundle, include)
                st.session_state['prediction_output'] = (vehicle, warnings, results, include)
            except Exception as error:
                st.error(f'Prediction failed: {error}')
        if 'prediction_output' in st.session_state:
            vehicle, warnings, results, last_include = st.session_state['prediction_output']
            if include != last_include:
                st.info('The prediction mode has changed. Submit the form to update the results.')
            else:
                st.caption(f"Last submitted vehicle: {vehicle['Model year']} {vehicle['Make']} · {vehicle['Vehicle class']}")
                for warning in warnings:
                    st.warning(warning)
                with st.expander('Submitted inputs and engineered features'):
                    st.dataframe(pd.DataFrame([vehicle]).T.rename(columns={0: 'Value'}).astype(str), use_container_width=True)
                show_predictions(results, bundle, last_include)
    with research_tab:
        st.subheader('Independent test results')
        st.caption('2,028 observations from held-out make–model groups; scores from the completed study, not live evaluation.')
        perf = pd.DataFrame(TEST_RESULTS, columns=['Experiment', 'Model', 'Test MAE (g/km)', 'Test RMSE (g/km)', 'Test R²'])
        st.dataframe(perf.round(4), hide_index=True, use_container_width=True)
        st.markdown('''**How to interpret the study**

- Gradient Boosting had the lowest validation RMSE in both experiments; Random Forest B had the lowest observed test RMSE in Experiment B.
- Fuel consumption is physically related to emissions, and Experiment B assumes it is already available. A conventional fuel-based calculation is a useful benchmark not tested here.
- High-emission vehicles and less common fuels may have larger errors. Results are limited to the dataset and split; real-world or future-vehicle accuracy is not established.
- The app is educational. Range checks cannot establish that a vehicle configuration is realistic, and these estimates are not certified measurements.''')


if __name__ == '__main__':
    main()
