# team_IIS
구예모, 김주형, 김준형 2025 spring semester 자기설계학기 결과물

## Signal Control code 

1. train.py(메인 학습 스크립트트)
전체 강화학습 과정을 시작하고 관리함.
Carla 시뮬레이터에 연결하고, 환경과 에이전트를 초기화하며, 에이전트의 학습 루프를 실행한다. 
학습된 모델을 저장하거나 불러오는 기능도 수행한다.

2. traffic_signal_env.py(강화학습 환경 세팅)
Carla 시뮬레이터 내의 교통 신호 제어 환경을 정의한다. 에이전트가 행동을 취하고, 그 결과가 상태로 변하며, 보상을 받는 상호작용이 일어나는 곳

3. yolo_detector.py(객체 탐지 모듈)
Carla 카메라로부터 받은 이미지를 입력으로 하여, YOLO모델을 사용해 이미지 내의 차량을 탐지하고, 정의퇸 폴리곤 내에 있는 차량 수를 계산하여 반환한다.

4. DQN_agent.py(강화학습 에이전트)
stable_baseline3 라이브러리의 DQN 알고리즘을 사용하여 신호 제어 정책을 학습한다. 환경으로부터 상태를 입력받아 행동을 결정하고
그 결과로 받은 보상을 통해 정책을 업데이트 한다.

```graph TD
    A[train.py 실행] --> B{CARLA 서버 실행 중?};
    B -- 예 --> C[CARLA 연결 및 월드 설정];
    C --> D[TrafficSignalEnv 객체 생성 \n (yolo_config 전달)];
    D -- "YoloDetector 객체 생성 (모델 로드 시도)" --> E[yolo_detector.py / YoloDetector];
    D -- "카메라 센서 스폰 및 listen 설정" --> F[CARLA 카메라 센서들];
    C --> G[TrafficDQNAgent 객체 생성 \n (env 전달)];
    G --> H[DQN_agent.py / TrafficDQNAgent];
    A -- "agent.learn() 호출" --> I[학습 루프 시작 (SB3)];

    subgraph 학습_타임스텝_반복 [매 타임스텝 (10초 제어 주기)]
        J[에이전트: 현재 상태에서 행동 결정 \n (H.model.predict)] --> K[TrafficSignalEnv: env.step(action) 호출];
        K -- "신호 페이즈 변경/유지 \n (CARLA 신호등 제어)" --> L[CARLA 신호등];
        K -- "10초간 world.tick() 반복" --> M[CARLA 시뮬레이션 진행];
        M -- "이미지 생성" --> F;
        F -- "이미지 수신 (콜백)" --> N[TrafficSignalEnv: \n _process_camera_data \n (이미지를 버퍼에 저장)];
        K -- "10초 후 _update_vehicle_counts() 호출" --> O[TrafficSignalEnv: \n 버퍼 이미지들로 YOLO 처리 요청];
        O -- "detect_vehicles_in_lanes(image, cam_id) 호출" --> P[yolo_detector.py: \n YOLO 추론 및 폴리곤 내 차량 수 계산];
        P -- "차량 수 반환" --> O;
        O -- "self.vehicle_counts 업데이트" --> Q[TrafficSignalEnv: \n 다음 상태(_get_state) 생성];
        Q -- "보상(_calculate_reward) 계산" --> R[TrafficSignalEnv: \n (next_state, reward, ...) 반환];
        R --> S[에이전트: 경험 저장 및 모델 학습 \n (H.model 리플레이 버퍼, 학습)];
    end

    I --> J;
    S --> J;

    H -- "주기적 모델 저장/평가 (콜백)" --> T[파일 시스템: \n 체크포인트/로그 저장 \n (config.py 경로 참조)];
    H -- "TensorBoard 로그 기록" --> T;```
