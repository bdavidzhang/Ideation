import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import os
import time
from pathlib import Path
import logging
from collections import deque
import mimetypes

class PDFScraper:
    def __init__(self, base_url, download_dir="downloaded_pdfs", max_depth=3, delay=1):
        """
        Initialize the PDF scraper
        
        Args:
            base_url (str): Starting URL to scrape
            download_dir (str): Directory to save PDFs
            max_depth (int): Maximum recursion depth
            delay (float): Delay between requests in seconds
        """
        self.base_url = base_url
        self.base_domain = urlparse(base_url).netloc
        self.download_dir = Path(download_dir)
        self.max_depth = max_depth
        self.delay = delay
        self.visited_urls = set()
        self.downloaded_pdfs = set()
        self.session = requests.Session()
        
        # URLs to avoid during scraping
        self.urls_to_avoid = {
            # Common administrative pages
            'privacy', 'policy', 'terms', 'legal', 'disclaimer',
            'cookie', 'about', 'contact', 'support', 'help',
            'login', 'signup', 'register', 'auth', 'account',
            'admin', 'dashboard', 'profile', 'settings',
            # Social media and external links
            'facebook.com', 'twitter.com', 'linkedin.com', 'instagram.com',
            'youtube.com', 'github.com', 'google.com', 'mailto:',
            # Common non-content pages
            'search', 'sitemap', 'rss', 'feed', 'archive',
            'tag', 'category', 'newsletter', 'subscribe',
            # File types to avoid
            '.jpg', '.jpeg', '.png', '.gif', '.svg', '.ico',
            '.css', '.js', '.xml', '.json', '.zip', '.rar',
            # Common paths to avoid
            '/wp-admin/', '/admin/', '/cgi-bin/', '/api/',
            '/assets/', '/static/', '/images/', '/css/', '/js/',
            'https://openreview.net/', 'https://iclr.cc/Conferences/2025'
        }
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Create download directory
        self.download_dir.mkdir(exist_ok=True)
        
        # Set user agent to be respectful
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def is_pdf_url(self, url):
        """Check if URL points to a PDF file"""
        # Check file extension
        if url.lower().endswith('.pdf'):
            return True
        
        # Check if it's a direct PDF link by making a HEAD request
        try:
            response = self.session.head(url, timeout=10, allow_redirects=True)
            content_type = response.headers.get('content-type', '').lower()
            return 'application/pdf' in content_type
        except:
            return False
    
    def should_avoid_url(self, url):
        """Check if URL should be avoided based on patterns"""
        url_lower = url.lower()
        
        # Check against all patterns in urls_to_avoid
        for pattern in self.urls_to_avoid:
            if pattern in url_lower:
                return True
        
        return False
    
    def is_valid_url(self, url):
        """Check if URL is valid and belongs to the same domain"""
        try:
            parsed = urlparse(url)
            # Only process URLs from the same domain
            if parsed.netloc != self.base_domain or parsed.scheme not in ['http', 'https']:
                return False
            
            # Check if URL should be avoided
            if self.should_avoid_url(url):
                return False
                
            return True
        except:
            return False
    
    def download_pdf(self, pdf_url):
        """Download a PDF file"""
        if pdf_url in self.downloaded_pdfs:
            return False
        
        try:
            self.logger.info(f"Downloading PDF: {pdf_url}")
            response = self.session.get(pdf_url, timeout=30, stream=True)
            response.raise_for_status()
            
            # Generate filename
            filename = os.path.basename(urlparse(pdf_url).path)
            if not filename or not filename.endswith('.pdf'):
                filename = f"pdf_{len(self.downloaded_pdfs) + 1}.pdf"
            
            # Ensure unique filename
            counter = 1
            original_filename = filename
            while (self.download_dir / filename).exists():
                name, ext = os.path.splitext(original_filename)
                filename = f"{name}_{counter}{ext}"
                counter += 1
            
            filepath = self.download_dir / filename
            
            # Download file
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            
            self.downloaded_pdfs.add(pdf_url)
            self.logger.info(f"Downloaded: {filename}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error downloading {pdf_url}: {str(e)}")
            return False
    
    def extract_links(self, html_content, base_url):
        """Extract all links from HTML content"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            links = set()
            
            # Find all anchor tags with href attributes
            for link in soup.find_all('a', href=True):
                href = link['href'].strip()
                if href:
                    # Convert relative URLs to absolute
                    absolute_url = urljoin(base_url, href)
                    # Remove fragment identifiers
                    absolute_url = absolute_url.split('#')[0]
                    links.add(absolute_url)
            
            return links
        except Exception as e:
            self.logger.error(f"Error extracting links: {str(e)}")
            return set()
    
    def scrape_page(self, url, depth=0):
        """Scrape a single page for PDFs and links"""
        if depth > self.max_depth or url in self.visited_urls:
            return []
        
        if not self.is_valid_url(url):
            return []
        
        self.visited_urls.add(url)
        pdf_links = []
        
        try:
            self.logger.info(f"Scraping (depth {depth}): {url}")
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            # Check if this page itself is a PDF
            content_type = response.headers.get('content-type', '').lower()
            if 'application/pdf' in content_type:
                pdf_links.append(url)
                return pdf_links
            
            # Extract links from HTML content
            links = self.extract_links(response.text, url)
            
            # Process each link
            for link in links:
                if link in self.visited_urls:
                    continue
                
                # Check if it's a PDF
                if self.is_pdf_url(link):
                    pdf_links.append(link)
                elif depth < self.max_depth and self.is_valid_url(link):
                    # Recursively scrape subpages
                    time.sleep(self.delay)  # Be respectful
                    sub_pdfs = self.scrape_page(link, depth + 1)
                    pdf_links.extend(sub_pdfs)
            
        except Exception as e:
            self.logger.error(f"Error scraping {url}: {str(e)}")
        
        return pdf_links
    
    def scrape_and_download(self):
        """Main method to scrape and download all PDFs"""
        self.logger.info(f"Starting PDF scrape of {self.base_url}")
        self.logger.info(f"Max depth: {self.max_depth}, Download directory: {self.download_dir}")
        
        try:
            # Find all PDF links
            pdf_links = self.scrape_page(self.base_url)
            
            if not pdf_links:
                self.logger.info("No PDF files found.")
                return
            
            self.logger.info(f"Found {len(pdf_links)} PDF file(s)")
            
            # Download all PDFs
            downloaded_count = 0
            for pdf_url in pdf_links:
                time.sleep(self.delay)  # Be respectful
                if self.download_pdf(pdf_url):
                    downloaded_count += 1
            
            self.logger.info(f"Successfully downloaded {downloaded_count} PDF file(s)")
            self.logger.info(f"Files saved to: {self.download_dir.absolute()}")
            
        except KeyboardInterrupt:
            self.logger.info("Scraping interrupted by user")
        except Exception as e:
            self.logger.error(f"Unexpected error: {str(e)}")

def main():
    """Example usage"""
    # Configuration
    target_url = input("Enter the website URL to scrape: ").strip()
    
    if not target_url:
        print("No URL provided. Using example URL.")
        target_url = "https://example.com"
    
    # Ensure URL has proper scheme
    if not target_url.startswith(('http://', 'https://')):
        target_url = 'https://' + target_url
    
    download_directory = input("Enter download directory (press Enter for 'downloaded_pdfs'): ").strip()
    if not download_directory:
        download_directory = "downloaded_pdfs"
    
    max_depth = input("Enter maximum depth (press Enter for 3): ").strip()
    try:
        max_depth = int(max_depth) if max_depth else 3
    except ValueError:
        max_depth = 3
    
    delay = input("Enter delay between requests in seconds (press Enter for 1): ").strip()
    try:
        delay = float(delay) if delay else 1.0
    except ValueError:
        delay = 1.0
    
    # Create and run scraper
    scraper = PDFScraper(
        base_url=target_url,
        download_dir=download_directory,
        max_depth=max_depth,
        delay=delay
    )
    
    scraper.scrape_and_download()

if __name__ == "__main__":
    main()