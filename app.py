from flask import Flask, render_template, request, send_from_directory
import random, os
from werkzeug.utils import secure_filename
from functions import img_predict, get_diseases_classes, get_crop_recommendation, get_fertilizer_recommendation, soil_types, Crop_types, crop_list


app = Flask(__name__)
random.seed(0)
app.config['SECRET_KEY'] = os.urandom(24)

UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'

dir_path = os.path.dirname(os.path.realpath(__file__))

@app.route('/', methods=['GET', 'POST'])
def index():
	return render_template('index.html')

@app.route('/crop-recommendation', methods=['GET', 'POST'])
def crop_recommendation():
	if request.method == "POST":
		to_predict_list = request.form.to_dict()
		to_predict_list = list(to_predict_list.values())
		to_predict_list = list(map(float, to_predict_list))
		result = get_crop_recommendation(to_predict_list)
		return render_template("recommend_result.html", result=result)
	else:
		return render_template('crop-recommend.html')

@app.route('/fertilizer-recommendation', methods=['GET', 'POST'])
def fertilizer_recommendation():
	if request.method == "POST":
		to_predict_list = request.form.to_dict()
		to_predict_list = list(to_predict_list.values())
		to_predict_list = list(map(float, to_predict_list))
		result = get_fertilizer_recommendation(
			num_features=to_predict_list[:-2],
			cat_features=to_predict_list[-2:]
		)
		return render_template("recommend_result.html", result=result)
	else:
		return render_template(
			'fertilizer-recommend.html', 
			soil_types=enumerate(soil_types),
			crop_types=enumerate(Crop_types)
		)

	
@app.route('/crop-disease', methods=['POST','GET'])
def find_crop_disease():
	if request.method=="GET":
		return render_template('crop-disease.html', crops=crop_list)
	else:
		# Validate file is present
		if 'file' not in request.files:
			return render_template('crop-disease.html', crops=crop_list, error="No file uploaded")
		
		file = request.files["file"]
		
		# Validate file has a name
		if file.filename == '':
			return render_template('crop-disease.html', crops=crop_list, error="No file selected")
		
		crop = request.form.get("crop")
		
		# Validate crop is selected
		if not crop:
			return render_template('crop-disease.html', crops=crop_list, error="Please select a crop")

		basepath = os.path.dirname(__file__)
		uploads_dir = os.path.join(basepath, 'uploads')
		
		# Ensure uploads directory exists
		os.makedirs(uploads_dir, exist_ok=True)
		
		file_path = os.path.join(uploads_dir, secure_filename(file.filename))
		
		try:
			file.save(file_path)
			
			# Validate the saved file
			if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
				return render_template('crop-disease.html', crops=crop_list, error="Failed to save file or file is empty")
			
			prediction = img_predict(file_path, crop)
			result = get_diseases_classes(crop, prediction)

			return render_template('disease-prediction-result.html', image_file_name=file.filename, result=result)
		except Exception as e:
			# Clean up the file if there's an error
			if os.path.exists(file_path):
				try:
					os.remove(file_path)
				except:
					pass
			return render_template('crop-disease.html', crops=crop_list, error=f"Error processing image: {str(e)}")

@app.route('/uploads/<filename>')
def send_file(filename):
	return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
	app.run(debug=True)