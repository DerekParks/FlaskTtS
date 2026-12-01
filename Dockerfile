FROM nvidia/cuda:12.8.0-base-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    curl \
    ffmpeg \
    cmake \
    g++ \
    python3-dev
RUN python3 -m pip install --upgrade pip
RUN git clone https://github.com/espeak-ng/espeak-ng/
RUN mkdir espeak-ng/build
WORKDIR /espeak-ng/build
RUN cmake .. -DCMAKE_INSTALL_PREFIX=/usr -DBUILD_SHARED_LIBS=ON
RUN make
RUN make install
RUN ldconfig
WORKDIR /
RUN curl -s https://packagecloud.io/install/repositories/github/git-lfs/script.deb.sh | bash
RUN apt-get install git-lfs
RUN git clone https://huggingface.co/yl4579/StyleTTS2-LJSpeech/
RUN mkdir /FlaskTtS
RUN ln -s /StyleTTS2-LJSpeech/Models /FlaskTtS/Models
ADD Utils /FlaskTtS/Utils
WORKDIR /FlaskTtS

RUN pip3 install --upgrade pip
RUN pip3 install nltk
RUN python3 -c "import nltk;nltk.download('punkt_tab')"

# Install PyTorch with CUDA 12.8 for Blackwell (RTX 50xx / sm_120) support
RUN pip3 install torch==2.7.0 torchaudio==2.7.0 \
    --index-url https://download.pytorch.org/whl/cu128

ADD requirements.txt /FlaskTtS/requirements.txt
RUN pip3 install -r requirements.txt

RUN pip3 install -I phonemizer-fork==3.3.2

COPY entrypoint.sh /FlaskTtS/
RUN chmod +x /FlaskTtS/entrypoint.sh

ADD voices /FlaskTtS/voices
ADD pyproject.toml /FlaskTtS/pyproject.toml
ADD flasktts/ /FlaskTtS/flasktts

RUN pip3 install -e .
# qwen-tts needs newer accelerate/transformers than styletts2 pins; install last to override
RUN pip3 install qwen-tts
RUN python3 -m spacy download en_core_web_sm

ENV PYTHONUNBUFFERED=1
CMD ["/FlaskTtS/entrypoint.sh"]
