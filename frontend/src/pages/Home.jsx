import UploadCard from '../components/UploadCard'
import ModelStatus from '../components/ModelStatus'

export default function Home() {
  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-3xl font-semibold">Automatic Disease Detection</h1>
        <p className="text-muted mt-1">Upload a medical image to get an instant analysis result.</p>
      </div>
      <ModelStatus />
      <UploadCard />
    </section>
  )
} 