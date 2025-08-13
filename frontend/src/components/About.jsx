export default function About() {
  return (
    <div className="prose max-w-none">
      <h2 className="text-2xl font-semibold mb-2">About This Project</h2>
      <p>
        This academic project demonstrates a complete pipeline for automatic disease detection from medical images.
        The current model is a lightweight placeholder to keep the project runnable without heavy ML dependencies.
        Replace it with a real pre-trained model for production or research.
      </p>
      <ul className="list-disc ml-5">
        <li>Upload medical images and receive a prediction with confidence</li>
        <li>View disease descriptions and preventive measures</li>
        <li>Session-based history and downloadable PDF reports</li>
        <li>Modern, responsive UI built with React and TailwindCSS</li>
      </ul>
      <p className="text-sm text-muted">
        Disclaimer: For educational purposes only. Not a medical device. Always consult licensed professionals for diagnosis and treatment.
      </p>
    </div>
  )
} 