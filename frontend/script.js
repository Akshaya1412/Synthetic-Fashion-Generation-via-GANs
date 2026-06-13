document.addEventListener('DOMContentLoaded', () => {
    const generateBtn = document.getElementById('generate-btn');
    const imageElement = document.getElementById('generated-image');
    const imageWrapper = document.querySelector('.image-wrapper');
    const statusText = document.getElementById('status');
    const API_URL = 'http://127.0.0.1:5000/generate'; // Default Flask port

    const synthesizeDesign = async () => {
        // Update UI state
        imageWrapper.classList.add('loading');
        generateBtn.disabled = true;
        generateBtn.style.opacity = '0.7';
        statusText.textContent = 'Synthesizing layout...';

        try {
            // Give a slight visual delay for effect, even if local inference is fast
            const start = Date.now();
            
            const response = await fetch(API_URL);
            
            if (!response.ok) {
                throw new Error(`Server responded with status: ${response.status}`);
            }
            
            const data = await response.json();
            
            const elapsed = Date.now() - start;
            const minDelay = 600; // Force min delay for animation aesthetic
            
            if (elapsed < minDelay) {
                await new Promise(resolve => setTimeout(resolve, minDelay - elapsed));
            }

            if (data.image) {
                // Set the base64 image 
                imageElement.src = `data:image/png;base64,${data.image}`;
                statusText.textContent = 'Generation complete.';
            } else {
                throw new Error('No image context received from API');
            }

        } catch (error) {
            console.error('Error generating image:', error);
            statusText.textContent = 'Error connecting to GAN backend. Ensure server is running.';
            // Add a visual error state
            statusText.style.color = '#ef4444'; 
            setTimeout(() => { statusText.style.color = 'var(--text-muted)'; }, 3000);
        } finally {
            // Revert UI state
            imageWrapper.classList.remove('loading');
            generateBtn.disabled = false;
            generateBtn.style.opacity = '1';
        }
    };

    generateBtn.addEventListener('click', synthesizeDesign);
});
