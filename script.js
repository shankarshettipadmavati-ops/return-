// Ensure the model name matches exactly what you exported in Python
const MODEL_PATH = './model.onnx';

async function predict() {
    const btn = document.getElementById('predict-btn');
    const resultDiv = document.getElementById('result-container');
    const resultText = document.getElementById('result-text');

    try {
        btn.innerText = "Processing...";
        btn.disabled = true;

        // 1. Create Inference Session
        const session = await ort.InferenceSession.create(MODEL_PATH);

        // 2. Gather data from the form
        // Order must match the 'features' list from your Python training script!
        const inputs = [
            parseFloat(document.getElementById('category').value),
            parseFloat(document.getElementById('price').value),
            parseFloat(document.getElementById('qty').value),
            parseFloat(document.getElementById('discount').value),
            parseFloat(document.getElementById('shipping').value),
            parseFloat(document.getElementById('payment').value),
            parseFloat(document.getElementById('age').value),
            parseFloat(document.getElementById('gender').value)
        ];

        // 3. Prepare Tensor (Shape [1, 8] for 1 row, 8 columns)
        const tensorData = Float32Array.from(inputs);
        const tensor = new ort.Tensor('float32', tensorData, [1, 8]);

        // 4. Run Model (assuming the input name is 'float_input')
        const feeds = { float_input: tensor };
        const results = await session.run(feeds);
        
        // 5. Display Result
        const prediction = results.label.data[0]; // 0 or 1
        
        resultDiv.classList.remove('hidden', 'return-high', 'return-low');
        if (prediction === 1) {
            resultText.innerText = "High Risk: Likely Return";
            resultDiv.classList.add('return-high');
        } else {
            resultText.innerText = "Low Risk: Likely Kept";
            resultDiv.classList.add('return-low');
        }

    } catch (e) {
        console.error("Inference failed:", e);
        alert("Model failed to load. Make sure model.onnx is in the same folder.");
    } finally {
        btn.innerText = "Analyze Risk";
        btn.disabled = false;
    }
}

document.getElementById('predict-btn').addEventListener('click', predict);