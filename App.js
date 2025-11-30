import React, { useState } from 'react';

function App() {
  const [sequence, setSequence] = useState('');
  const [prediction, setPrediction] = useState('');

  const handlePredict = async () => {
    const res = await fetch('http://localhost:5000/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({sequence}),
    });
    const data = await res.json();
    setPrediction(data.prediction);
  };

  return (
    <div>
      <h1>Protein SS Predictor</h1>
      <textarea value={sequence} onChange={(e) => setSequence(e.target.value)} />
      <button onClick={handlePredict}>Predict</button>
      <p>Prediction: {prediction}</p>
    </div>
  );
}

export default App;
