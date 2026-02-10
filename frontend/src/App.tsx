import { useState } from 'react'
import { Upload, Brain, Loader2, CheckCircle2, AlertCircle, Download, Clock, Percent, Info, History, Trash2 } from 'lucide-react'
import axios from 'axios'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Alert, AlertDescription } from '@/components/ui/alert'

const API_URL = 'http://localhost:8000'

interface SegmentationResult {
  success: boolean
  original_image: string
  segmentation_mask: string
  overlay: string
  model: string
  device: string
  metrics?: {
    dice_score?: number
    confidence?: number
    coverage?: number
    processing_time?: number
    inference_time?: number
  }
  timestamp?: string
  filename?: string
}

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<SegmentationResult | null>(null)
  const [error, setError] = useState<string>('')
  const [history, setHistory] = useState<SegmentationResult[]>([])
  const [showInfo, setShowInfo] = useState(false)

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file) {
      setSelectedFile(file)
      setPreviewUrl(URL.createObjectURL(file))
      setResult(null)
      setError('')
    }
  }

  const handleSegment = async () => {
    if (!selectedFile) return

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', selectedFile)

      const response = await axios.post<SegmentationResult>(
        `${API_URL}/segment`,
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        }
      )

      const resultWithMeta = {
        ...response.data,
        timestamp: new Date().toISOString(),
        filename: selectedFile.name
      }

      setResult(resultWithMeta)
      
      // Add to history (keep last 5)
      setHistory(prev => [resultWithMeta, ...prev].slice(0, 5))
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to segment image. Please try again.')
      console.error('Segmentation error:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    const file = event.dataTransfer.files[0]
    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file)
      setPreviewUrl(URL.createObjectURL(file))
      setResult(null)
      setError('')
    }
  }

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault()
  }

  const downloadImage = (imageData: string, filename: string) => {
    const link = document.createElement('a')
    link.href = `data:image/png;base64,${imageData}`
    link.download = filename
    link.click()
  }

  const clearHistory = () => {
    setHistory([])
  }

  const loadFromHistory = (item: SegmentationResult) => {
    setResult(item)
    setSelectedFile(null)
    setPreviewUrl('')
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50">
      {/* Header */}
      <header className="border-b bg-white/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Brain className="w-8 h-8 text-blue-600" />
              <div>
                <h1 className="text-2xl font-bold text-gray-900">Medical Image Segmentation</h1>
                <p className="text-sm text-gray-600">AI-Powered ROP Detection using TransUNet</p>
              </div>
            </div>
            <Button
              onClick={() => setShowInfo(!showInfo)}
              variant="outline"
              className="gap-2"
            >
              <Info className="w-4 h-4" />
              {showInfo ? 'Hide' : 'Show'} Info
            </Button>
          </div>
        </div>
      </header>

      {/* Info Panel */}
      {showInfo && (
        <div className="bg-blue-50 border-b border-blue-200">
          <div className="container mx-auto px-4 py-6">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <Card className="p-4">
                <h3 className="font-semibold mb-2 flex items-center gap-2">
                  <Brain className="w-4 h-4 text-blue-600" />
                  About TransUNet
                </h3>
                <p className="text-sm text-gray-600">
                  Hybrid CNN-Transformer architecture achieving 61.89% Dice score. 
                  Combines convolutional neural networks with transformer attention for superior segmentation.
                </p>
              </Card>
              <Card className="p-4">
                <h3 className="font-semibold mb-2 flex items-center gap-2">
                  <Upload className="w-4 h-4 text-purple-600" />
                  How to Use
                </h3>
                <p className="text-sm text-gray-600">
                  1. Upload a fundus image<br/>
                  2. Click "Segment Image"<br/>
                  3. View & download results<br/>
                  4. Check history tab
                </p>
              </Card>
              <Card className="p-4">
                <h3 className="font-semibold mb-2 flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-green-600" />
                  Features
                </h3>
                <p className="text-sm text-gray-600">
                  • GPU processing<br/>
                  • Performance metrics<br/>
                  • Download results<br/>
                  • History tracking
                </p>
              </Card>
            </div>
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        {/* Upload Section */}
        <Card className="p-8 mb-8 border-2 border-dashed">
          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            className="flex flex-col items-center justify-center space-y-4"
          >
            <div className="p-4 rounded-full bg-blue-100">
              <Upload className="w-12 h-12 text-blue-600" />
            </div>
            
            <div className="text-center">
              <h2 className="text-xl font-semibold mb-2">Upload Fundus Image</h2>
              <p className="text-gray-600 mb-4">
                Drag and drop or click to select a retinal image for segmentation
              </p>
            </div>

            <div className="flex gap-4">
              <Button
                onClick={() => document.getElementById('file-input')?.click()}
                variant="default"
                size="lg"
                className="gap-2"
              >
                <Upload className="w-4 h-4" />
                Select Image
              </Button>
              
              {selectedFile && (
                <Button
                  onClick={handleSegment}
                  disabled={loading}
                  size="lg"
                  className="gap-2 bg-green-600 hover:bg-green-700"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <Brain className="w-4 h-4" />
                      Segment Image
                    </>
                  )}
                </Button>
              )}
            </div>

            <input
              id="file-input"
              type="file"
              accept="image/*"
              onChange={handleFileSelect}
              className="hidden"
            />

            {selectedFile && (
              <p className="text-sm text-gray-600">
                Selected: <span className="font-medium">{selectedFile.name}</span>
              </p>
            )}
          </div>
        </Card>

        {/* Error Alert */}
        {error && (
          <Alert variant="destructive" className="mb-8">
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {/* Performance Metrics */}
        {result && result.metrics && (
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4 mb-8">
            <Card className="p-4">
              <div className="flex items-center gap-2 text-sm text-gray-600 mb-1">
                <CheckCircle2 className="w-4 h-4" />
                Dice Score
              </div>
              <div className="text-2xl font-bold text-green-600">
                {result.metrics.dice_score}%
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center gap-2 text-sm text-gray-600 mb-1">
                <Percent className="w-4 h-4" />
                Confidence
              </div>
              <div className="text-2xl font-bold text-blue-600">
                {result.metrics.confidence}%
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center gap-2 text-sm text-gray-600 mb-1">
                <Percent className="w-4 h-4" />
                Coverage
              </div>
              <div className="text-2xl font-bold text-purple-600">
                {result.metrics.coverage}%
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center gap-2 text-sm text-gray-600 mb-1">
                <Clock className="w-4 h-4" />
                Processing
              </div>
              <div className="text-2xl font-bold text-orange-600">
                {result.metrics.processing_time}s
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center gap-2 text-sm text-gray-600 mb-1">
                <Brain className="w-4 h-4" />
                Inference
              </div>
              <div className="text-2xl font-bold text-indigo-600">
                {result.metrics.inference_time}s
              </div>
            </Card>
          </div>
        )}

        {/* Results Section */}
        {(previewUrl || result) && (
          <>
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-xl font-semibold">Segmentation Results</h2>
              {result && (
                <div className="flex gap-2 flex-wrap">
                  <Button
                    onClick={() => downloadImage(result.segmentation_mask, `mask_${result.filename || 'result'}.png`)}
                    variant="outline"
                    size="sm"
                    className="gap-2"
                  >
                    <Download className="w-4 h-4" />
                    Download Mask
                  </Button>
                  <Button
                    onClick={() => downloadImage(result.overlay, `overlay_${result.filename || 'result'}.png`)}
                    variant="outline"
                    size="sm"
                    className="gap-2"
                  >
                    <Download className="w-4 h-4" />
                    Download Overlay
                  </Button>
                </div>
              )}
            </div>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Original Image */}
            <Card className="p-6">
              <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                <div className="w-2 h-2 bg-blue-600 rounded-full"></div>
                Original Image
              </h3>
              <div className="aspect-square bg-gray-100 rounded-lg overflow-hidden">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt="Original"
                    className="w-full h-full object-contain"
                  />
                )}
              </div>
            </Card>

            {/* Segmentation Mask */}
            {result && (
              <Card className="p-6">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <div className="w-2 h-2 bg-purple-600 rounded-full"></div>
                  Segmentation Mask
                </h3>
                <div className="aspect-square bg-gray-100 rounded-lg overflow-hidden">
                  <img
                    src={`data:image/png;base64,${result.segmentation_mask}`}
                    alt="Segmentation Mask"
                    className="w-full h-full object-contain"
                  />
                </div>
              </Card>
            )}

            {/* Overlay */}
            {result && (
              <Card className="p-6">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <div className="w-2 h-2 bg-green-600 rounded-full"></div>
                  Overlay Result
                </h3>
                <div className="aspect-square bg-gray-100 rounded-lg overflow-hidden">
                  <img
                    src={`data:image/png;base64,${result.overlay}`}
                    alt="Overlay"
                    className="w-full h-full object-contain"
                  />
                </div>
              </Card>
            )}
          </div>
          </>
        )}

        {/* History Section */}
        {history.length > 0 && (
          <Card className="p-6 mb-8">
            <div className="flex justify-between items-center mb-4">
              <h2 className="text-xl font-semibold flex items-center gap-2">
                <History className="w-5 h-5" />
                Recent Results ({history.length})
              </h2>
              <Button
                onClick={clearHistory}
                variant="outline"
                size="sm"
                className="gap-2"
              >
                <Trash2 className="w-4 h-4" />
                Clear History
              </Button>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
              {history.map((item, index) => (
                <button
                  key={index}
                  onClick={() => loadFromHistory(item)}
                  className="p-3 border rounded-lg hover:bg-gray-50 transition-colors text-left"
                >
                  <div className="aspect-square bg-gray-100 rounded mb-2 overflow-hidden">
                    <img
                      src={`data:image/png;base64,${item.overlay}`}
                      alt={`Result ${index + 1}`}
                      className="w-full h-full object-cover"
                    />
                  </div>
                  <p className="text-xs text-gray-600 truncate">{item.filename}</p>
                  {item.metrics && (
                    <p className="text-xs text-gray-500">
                      {item.metrics.dice_score}% Dice
                    </p>
                  )}
                </button>
              ))}
            </div>
          </Card>
        )}

        {/* Info Card */}
        {result && (
          <Card className="p-6 mb-8 bg-gradient-to-r from-blue-50 to-purple-50">
            <div className="flex items-start gap-3">
              <CheckCircle2 className="w-6 h-6 text-green-600 mt-1" />
              <div className="flex-1">
                <h3 className="text-lg font-semibold mb-2">Segmentation Complete</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm text-gray-700">
                  <div>
                    <p><span className="font-medium">Model:</span> {result.model}</p>
                    <p><span className="font-medium">Device:</span> {result.device}</p>
                    <p><span className="font-medium">Filename:</span> {result.filename}</p>
                  </div>
                  <div>
                    {result.timestamp && (
                      <p><span className="font-medium">Time:</span> {new Date(result.timestamp).toLocaleTimeString()}</p>
                    )}
                    {result.metrics && (
                      <>
                        <p><span className="font-medium">Dice Score:</span> {result.metrics.dice_score}%</p>
                        <p><span className="font-medium">Coverage:</span> {result.metrics.coverage}%</p>
                      </>
                    )}
                  </div>
                </div>
                <p className="text-gray-600 mt-3">
                  The green overlay highlights the segmented regions detected by the TransUNet model,
                  trained specifically for Retinopathy of Prematurity (ROP) detection on HVDROPDB dataset.
                </p>
              </div>
            </div>
          </Card>
        )}

        {/* Features */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-12">
          <Card className="p-6 text-center">
            <div className="w-12 h-12 bg-blue-100 rounded-full flex items-center justify-center mx-auto mb-4">
              <Brain className="w-6 h-6 text-blue-600" />
            </div>
            <h3 className="font-semibold mb-2">TransUNet Model</h3>
            <p className="text-sm text-gray-600">
              State-of-the-art hybrid CNN-Transformer architecture achieving 61.89% Dice score
            </p>
          </Card>

          <Card className="p-6 text-center">
            <div className="w-12 h-12 bg-purple-100 rounded-full flex items-center justify-center mx-auto mb-4">
              <Clock className="w-6 h-6 text-purple-600" />
            </div>
            <h3 className="font-semibold mb-2">Real-time Processing</h3>
            <p className="text-sm text-gray-600">
              Automatic segmentation in under 10 seconds using GPU acceleration with CUDA
            </p>
          </Card>

          <Card className="p-6 text-center">
            <div className="w-12 h-12 bg-green-100 rounded-full flex items-center justify-center mx-auto mb-4">
              <CheckCircle2 className="w-6 h-6 text-green-600" />
            </div>
            <h3 className="font-semibold mb-2">Clinical Ready</h3>
            <p className="text-sm text-gray-600">
              Trained on HVDROPDB dataset for accurate ROP lesion detection in fundus images
            </p>
          </Card>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t mt-16 py-8 bg-white/80 backdrop-blur-sm">
        <div className="container mx-auto px-4 text-center text-sm text-gray-600">
          <p>© 2026 Medical Image Segmentation. Powered by TransUNet & FastAPI.</p>
          <p className="mt-2">Software Engineering Project - Automated ROP Detection System</p>
        </div>
      </footer>
    </div>
  )
}

export default App
