from flask import Flask, request, render_template, send_file
import os
from pose_analysis import process_video, analyze_angles

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return 'No file uploaded'
    file = request.files['file']
    if file.filename == '':
        return 'No selected file'
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(video_path)

    output_path = os.path.join(app.config['OUTPUT_FOLDER'], 'annotated_' + file.filename)
    angles_data = process_video(video_path, output_path)
    print("Angles data:", angles_data)

    analysis = analyze_angles(angles_data)
    print("Analysis data:", analysis)

    return render_template('result.html', video_url='annotated_' + file.filename, analysis=analysis)


@app.route('/download/<filename>')
def download(filename):
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename), as_attachment=True)


if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    app.run(debug=True)