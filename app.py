from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.parse, io, base64, sys, logging, warnings
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", message="findfont: Font family 'Poppins' not found")
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

plt.rcParams['font.family'] = 'Poppins'  
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

def load_data(filename='housing_data.csv'):
    try:
        df = pd.read_csv(filename)
        df['sqft'] = pd.to_numeric(df.get('sqft'), errors='coerce')
        df['price'] = pd.to_numeric(df.get('price'), errors='coerce')

        for c in ['bhk', 'washrooms', 'balconies', 'floor']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)
            else:
                df[c] = 0

        if 'location' not in df.columns:
            return None

        df.dropna(subset=['sqft', 'price', 'location'], inplace=True)
        return df
    except:
        return None

housing_data = load_data()

class DummyModel:
    def __init__(self, mean_price=1000000.0):
        self.mean_price = mean_price
    def predict(self, X):
        return [self.mean_price] * len(X)

def train_model(df):
    if df is None or df.empty:
        return DummyModel()
    try:
        numeric = ['sqft', 'bhk', 'washrooms', 'balconies', 'floor']
        categorical = ['location', 'area_type', 'property_type']
        for c in categorical:
            if c not in df.columns:
                df[c] = 'unknown'
        X, y = df[numeric + categorical], df['price']
        pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), categorical)], remainder='passthrough')
        pipe = Pipeline([('pre', pre), ('lr', LinearRegression())])
        pipe.fit(X, y)
        return pipe
    except:
        return DummyModel(float(df['price'].mean()))

model = train_model(housing_data)

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format='png', dpi=100)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def chart_top_locations():
    if housing_data is None or housing_data.empty: return None
    avg = housing_data.groupby('location')['price'].mean().sort_values(ascending=False).head(5)
    fig, ax = plt.subplots(figsize=(6,3))
    avg.plot(kind='bar', ax=ax)
    ax.set_title("Top 5 Locations")
    return fig_to_b64(fig)

def chart_bhk_dist():
    if housing_data is None or housing_data.empty: return None
    counts = housing_data['bhk'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4,3))
    ax.pie(counts, labels=[f"{i} BHK" for i in counts.index], autopct='%1.1f%%', startangle=90)
    ax.set_title("BHK Distribution")
    return fig_to_b64(fig)

def chart_price_vs_sqft(location=None, area_type=None, property_type=None, highlight=None):
    if housing_data is None or housing_data.empty: return None
    df = housing_data.copy()
    if location: df = df[df['location'] == location]
    if area_type: df = df[df['area_type'] == area_type]
    if property_type: df = df[df['property_type'] == property_type]
    if df.empty: return None
    fig, ax = plt.subplots(figsize=(6,3))
    ax.scatter(df['sqft'], df['price'], alpha=0.7)
    ax.set_xlabel('Sqft'); ax.set_ylabel('Price'); ax.set_title('Price vs Sqft')
    if highlight:
        ax.scatter([highlight[0]],[highlight[1]], color='red', s=120, marker='*')
    return fig_to_b64(fig)

HEADER = """
<!doctype html>
<html><head><meta charset="utf-8"><title>House Price Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap" rel="stylesheet">
<style>
body{margin:0;display:flex;background:#f3f6f9;font-family:'Poppins',sans-serif;}
.sidebar{width:200px;background:#11121a;color:white;padding:18px 12px;}
.nav-item{display:block;color:#ccc;text-decoration:none;padding:8px;margin:4px 0;border-radius:6px;}
.nav-item:hover,.active{background:#0d6b5a;color:white;}
.main{flex:1;padding:20px;text-align:center;}
.hero{background:linear-gradient(to right,#2193b0,#6dd5ed,#cc2b5e,#753a88);color:white;border-radius:14px;padding:40px;text-align:center;}
.hero h1{font-size:40px;margin:0;}
.hero p{font-size:18px;margin-top:10px;}
.features{display:flex;justify-content:center;gap:16px;margin-top:20px;flex-wrap:wrap;}
.feature-card{flex:1;min-width:200px;max-width:260px;background:white;color:#333;border-radius:12px;box-shadow:0 4px 12px rgba(0,0,0,0.1);padding:20px;}
.feature-card h3{margin-top:0;font-size:20px;}
.card{background:white;border-radius:12px;box-shadow:0 4px 12px rgba(0,0,0,0.05);padding:20px;margin:20px auto;width:70%;text-align:left;}
label{display:block;margin-top:8px;font-weight:600;text-align:left;}
input,select{width:100%;padding:10px;margin-top:6px;border:1px solid #ccc;border-radius:6px;font-size:16px;}
.btn{margin-top:15px;background:linear-gradient(to right,#2193b0,#6dd5ed,#cc2b5e,#753a88);color:white;border:none;padding:12px;border-radius:8px;width:100%;cursor:pointer;font-size:16px;font-weight:600;}
.result-box{background:#e8f8f4;color:#0b5b4a;font-weight:700;padding:15px;border-radius:8px;margin-top:15px;text-align:center;font-size:1.2em;}
.centered-img{max-width:90%;border-radius:8px;margin-top:10px;}
</style></head><body>
"""

FOOTER = "</body></html>"

def sidebar_html(active):
    def item(href, text, key):
        cls = "nav-item active" if key == active else "nav-item"
        return f'<a href="{href}" class="{cls}">{text}</a>'
    html = '<div class="sidebar"><h3>Menu</h3>'
    html += item("/", "Home", "home")
    html += item("/dashboard", "Dashboard", "dashboard")
    html += item("/predict", "Prediction", "predict")
    html += item("/about", "About", "about")
    html += "</div>"
    return html

def render_page(content, active="home"):
    return HEADER + sidebar_html(active) + f'<div class="main">{content}</div>' + FOOTER

def page_home():
    content = """
    <div class="hero">
        <h1>House Price Prediction</h1>
        <p>Advanced ML-powered predictions. Enter property details and get instant results!</p>
        <div class="features">
            <div class="feature-card"><h3>📊 Latest Model</h3><p>Trained with regression for accurate pricing.</p></div>
            <div class="feature-card"><h3>⚡ Fast & Accurate</h3><p>Get price predictions in seconds.</p></div>
            <div class="feature-card"><h3>🏡 Smart Insights</h3><p>Visual trends to help you make decisions.</p></div>
        </div>
    </div>
    """
    return render_page(content, "home")

def page_dashboard():
    top = chart_top_locations()
    bhk = chart_bhk_dist()
    content = '<div class="hero"><h1>Dashboard</h1><p>Visual insights from your housing dataset</p></div>'
    content += f'<div class="card"><h3>Top 5 Locations</h3>{ "<img class=centered-img src=data:image/png;base64,"+top+" />" if top else "No data" }</div>'
    content += f'<div class="card"><h3>BHK Distribution</h3>{ "<img class=centered-img src=data:image/png;base64,"+bhk+" />" if bhk else "No data" }</div>'
    return render_page(content, "dashboard")

def page_about():
    content = """
    <div class="hero">
        <h1>About this Project</h1>
        <p>This web app predicts house prices using regression models trained on your dataset.</p>
    </div>
    <div class="card">
        <h3>📌 What is this Project?</h3>
        <p>A Python-based house price predictor that estimates property prices from features like location, size, and BHK.</p>
    </div>
    <div class="card">
        <h3>⚙️ How it Works</h3>
        <p>The model is trained on your housing dataset. Enter property details, and it predicts the expected market price instantly.</p>
    </div>
    """
    return render_page(content, "about")

def page_predict(params=None):
    locs = sorted(housing_data['location'].unique()) if housing_data is not None else ['Unknown']
    options = "".join([f"<option value='{l}'>{l}</option>" for l in locs])
    result_html = ""
    if params:
        try:
            sqft = float(params.get('sqft',[0])[0])
            bhk = int(params.get('bhk',[0])[0])
            washrooms = int(params.get('washrooms',[0])[0])
            balconies = int(params.get('balconies',[0])[0])
            floor = int(params.get('floor',[0])[0])
            location = params.get('location',[''])[0]
            area_type = params.get('area_type',['built-up'])[0]
            property_type = params.get('property_type',['home'])[0]
            xnew = pd.DataFrame([{'sqft':sqft,'bhk':bhk,'washrooms':washrooms,'balconies':balconies,'floor':floor,'location':location,'area_type':area_type,'property_type':property_type}])
            pred = model.predict(xnew)[0]
            pv = chart_price_vs_sqft(location, area_type, property_type, highlight=(sqft,pred))
            result_html = f"<div class='result-box'>📈 Predicted Price: ₹{pred:,.2f}</div>"
            if pv: result_html += f"<img class='centered-img' src='data:image/png;base64,{pv}'/>"
        except Exception as e:
            result_html = f"<div class='result-box'>Error: {e}</div>"
    content = '<div class="hero"><h1>House Price Predictor</h1><p>Fill in property details and get instant predictions</p></div>'
    content += '<div class="card"><form action="/predict" method="get">'
    content += f'<label>Location</label><select name="location" required>{options}</select>'
    content += '<label>Sqft</label><input name="sqft" type="number" required>'
    content += '<label>BHK</label><input name="bhk" type="number" required>'
    content += '<label>Washrooms</label><input name="washrooms" type="number" required>'
    content += '<label>Balconies</label><input name="balconies" type="number">'
    content += '<label>Floor</label><input name="floor" type="number">'
    content += '<label>Area Type</label><select name="area_type"><option value="built-up">Built-up</option><option value="carpet">Carpet</option><option value="plot">Plot</option></select>'
    content += '<label>Property Type</label><select name="property_type"><option value="home">Home</option><option value="apartment">Apartment</option><option value="farmhouse">Farmhouse</option></select>'
    content += '<button class="btn" type="submit">Predict Price</button></form>'
    content += result_html + '</div>'
    return render_page(content, "predict")

# ---------- Server ----------
class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/" or path == "":
                page = page_home()
            elif path == "/dashboard":
                page = page_dashboard()
            elif path == "/about":
                page = page_about()
            elif path == "/predict":
                page = page_predict(params if params else None)
            else:
                self.send_response(404); self.end_headers(); self.wfile.write(b"404 Not Found"); return
            self.send_response(200)
            self.send_header("Content-type","text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page.encode("utf-8"))
        except Exception as e:
            self.send_response(500); self.end_headers(); self.wfile.write(f"Internal Error: {e}".encode("utf-8"))
    def log_message(self, format, *args): return

def run(port=8080):
    print(f"Server running at http://localhost:{port}")
    HTTPServer(('',port), RequestHandler).serve_forever()

if __name__ == "__main__":
    port = 8080
    if len(sys.argv) > 1:
        try: port = int(sys.argv[1])
        except: pass
    run(port)
