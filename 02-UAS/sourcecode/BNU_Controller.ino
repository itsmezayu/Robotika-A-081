/*
 * BNU_Controller.ino
 * ==================
 * Firmware Robot Cerdas Bela Negara (BNU) Generasi II — ESP32.
 *
 * Berdasarkan firmware asli `Robot.ino`, dengan pin dan protokol yang SAMA
 * PERSIS, sehingga program Python yang sudah ada tetap kompatibel.
 *
 * ---------------------------------------------------------------------------
 * PROTOKOL: satu byte ASCII per perintah
 * ---------------------------------------------------------------------------
 *   '0'  Berhenti
 *   '1'  Maju
 *   '2'  Belok kiri  (roda kiri mundur, kanan maju — putar di tempat)
 *   '3'  Belok kanan (roda kiri maju, kanan mundur — putar di tempat)
 *   '4'  Mundur
 *   '5'  Berhenti lalu belok kiri
 *
 * Balasan (baru): "OK:<perintah>" bila diterima, "ERR:<alasan>" bila tidak.
 * Balasan ini opsional; program Python tidak bergantung padanya.
 *
 * ---------------------------------------------------------------------------
 * PIN — SAMA DENGAN FIRMWARE ASLI (sudah diverifikasi)
 * ---------------------------------------------------------------------------
 *   Motor KIRI : IN1 = GPIO 22, IN2 = GPIO 23, EN (PWM) = GPIO 21
 *   Motor KANAN: IN1 = GPIO 17, IN2 = GPIO 18, EN (PWM) = GPIO 16
 *
 *   Driver motor  : L298N
 *   PWM           : 30 kHz, resolusi 8 bit, duty 215
 *   Serial        : 115200 baud
 *
 * ---------------------------------------------------------------------------
 * PERBAIKAN DIBANDINGKAN FIRMWARE ASLI
 * ---------------------------------------------------------------------------
 * 1. FAIL-SAFE. Firmware asli tidak punya timeout: kalau kabel USB lepas saat
 *    robot sedang maju, robot terus maju tanpa batas. Sekarang motor berhenti
 *    otomatis bila tidak ada perintah valid selama FAILSAFE_MS.
 * 2. KANAL PWM TERPISAH. Firmware asli memakai pwmChannel = 0 dan
 *    pwmChanne2 = 0 (typo), sehingga kedua pin EN menempel ke kanal yang sama.
 *    Sekarang motor kiri dan kanan punya kanal sendiri (0 dan 1), sehingga
 *    nanti bisa diberi kecepatan berbeda.
 * 3. PWM DIMATIKAN SAAT BERHENTI. Firmware asli tetap menulis duty 215 saat
 *    berhenti; sekarang duty dibuat 0 supaya benar-benar tidak ada daya.
 * 4. PERINTAH TIDAK DIKENAL DIBALAS. Firmware asli mengabaikan byte asing
 *    tanpa pemberitahuan; sekarang dibalas "ERR:UNKNOWN" agar mudah didiagnosis.
 * 5. SEMUA BYTE YANG MASUK DIPROSES. Firmware asli membaca satu byte per
 *    putaran loop; sekarang seluruh isi buffer dibaca agar tidak ada perintah
 *    yang tertinggal saat antrean menumpuk.
 *
 * Kompatibel dengan inti ESP32 2.x (ledcSetup/ledcAttachPin) dan 3.x
 * (ledcAttach), dipilih otomatis saat kompilasi.
 */

// ---------------------------------------------------------------------------
// Konfigurasi pin — JANGAN diubah kecuali rangkaiannya memang berbeda
// ---------------------------------------------------------------------------
const int motor1Pin1 = 22;   // Motor kiri  IN1
const int motor1Pin2 = 23;   // Motor kiri  IN2
const int enable1Pin = 21;   // Motor kiri  EN (PWM)

const int motor2Pin1 = 17;   // Motor kanan IN1
const int motor2Pin2 = 18;   // Motor kanan IN2
const int enable2Pin = 16;   // Motor kanan EN (PWM)

const int freq       = 30000;
const int resolution = 8;
const int dutyCycle  = 215;  // kecepatan normal (0-255)

// Dua kanal terpisah: 0 untuk kiri, 1 untuk kanan
const int pwmChannelLeft  = 0;
const int pwmChannelRight = 1;

// Fail-safe: hentikan motor bila tidak ada perintah valid selama ini
const unsigned long FAILSAFE_MS = 1000;

// ---------------------------------------------------------------------------
// Kompatibilitas API LEDC antara inti ESP32 2.x dan 3.x
// ---------------------------------------------------------------------------
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  #define PWM_SETUP(pin, ch, f, res)  ledcAttach((pin), (f), (res))
  #define PWM_WRITE(pin, ch, duty)    ledcWrite((pin), (duty))
#else
  #define PWM_SETUP(pin, ch, f, res)  do { ledcSetup((ch), (f), (res)); \
                                           ledcAttachPin((pin), (ch)); } while (0)
  #define PWM_WRITE(pin, ch, duty)    ledcWrite((ch), (duty))
#endif

// ---------------------------------------------------------------------------
// Keadaan
// ---------------------------------------------------------------------------
int  myData = 0;
unsigned long lastValidCmdMs = 0;
bool motorsActive = false;

// ---------------------------------------------------------------------------
// Gerak dasar. Setiap fungsi menetapkan KEDUA roda secara eksplisit, sehingga
// tidak ada keadaan roda yang tertinggal dari perintah sebelumnya.
// ---------------------------------------------------------------------------
void setDuty(int duty) {
  PWM_WRITE(enable1Pin, pwmChannelLeft, duty);
  PWM_WRITE(enable2Pin, pwmChannelRight, duty);
}

void robotStop() {
  digitalWrite(motor1Pin1, LOW);
  digitalWrite(motor1Pin2, LOW);
  digitalWrite(motor2Pin1, LOW);
  digitalWrite(motor2Pin2, LOW);
  setDuty(0);                 // benar-benar tanpa daya
  motorsActive = false;
}

void robotForward() {
  digitalWrite(motor1Pin1, HIGH);
  digitalWrite(motor1Pin2, LOW);
  digitalWrite(motor2Pin1, HIGH);
  digitalWrite(motor2Pin2, LOW);
  setDuty(dutyCycle);
  motorsActive = true;
}

void robotBackward() {
  digitalWrite(motor1Pin1, LOW);
  digitalWrite(motor1Pin2, HIGH);
  digitalWrite(motor2Pin1, LOW);
  digitalWrite(motor2Pin2, HIGH);
  setDuty(dutyCycle);
  motorsActive = true;
}

void robotTurnLeft() {
  digitalWrite(motor1Pin1, LOW);   // kiri mundur
  digitalWrite(motor1Pin2, HIGH);
  digitalWrite(motor2Pin1, HIGH);  // kanan maju
  digitalWrite(motor2Pin2, LOW);
  setDuty(dutyCycle);
  motorsActive = true;
}

void robotTurnRight() {
  digitalWrite(motor1Pin1, HIGH);  // kiri maju
  digitalWrite(motor1Pin2, LOW);
  digitalWrite(motor2Pin1, LOW);   // kanan mundur
  digitalWrite(motor2Pin2, HIGH);
  setDuty(dutyCycle);
  motorsActive = true;
}

// ---------------------------------------------------------------------------
// Menjalankan satu perintah
// ---------------------------------------------------------------------------
void executeCommand(int cmd) {
  switch (cmd) {
    case '1':
      robotForward();
      Serial.println(F("OK:1"));
      break;

    case '2':
      robotTurnLeft();
      Serial.println(F("OK:2"));
      delay(200);
      break;

    case '3':
      robotTurnRight();
      Serial.println(F("OK:3"));
      delay(200);
      break;

    case '4':
      robotBackward();
      Serial.println(F("OK:4"));
      break;

    case '5':
      robotStop();
      Serial.println(F("OK:5"));
      delay(200);
      robotTurnLeft();
      delay(200);
      break;

    case '0':
      robotStop();
      Serial.println(F("OK:0"));
      break;

    default:
      // Byte yang tidak dikenal tidak menggerakkan motor, tetapi dilaporkan.
      Serial.println(F("ERR:UNKNOWN"));
      break;
  }
}

// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);

  pinMode(motor1Pin1, OUTPUT);
  pinMode(motor1Pin2, OUTPUT);
  pinMode(enable1Pin,  OUTPUT);
  pinMode(motor2Pin1, OUTPUT);
  pinMode(motor2Pin2, OUTPUT);
  pinMode(enable2Pin,  OUTPUT);

  PWM_SETUP(enable1Pin, pwmChannelLeft,  freq, resolution);
  PWM_SETUP(enable2Pin, pwmChannelRight, freq, resolution);

  robotStop();
  lastValidCmdMs = millis();

  Serial.println(F("BNU_Controller siap (fail-safe aktif)"));
}

void loop() {
  // Baca seluruh byte yang tersedia; yang terakhir menang, sama seperti
  // perilaku "perintah terbaru" pada firmware asli.
  while (Serial.available() > 0) {
    int incoming = Serial.read();
    if (incoming < 0) {
      break;
    }
    myData = incoming;
    executeCommand(myData);
    lastValidCmdMs = millis();
  }

  // FAIL-SAFE: hentikan motor bila perintah terhenti.
  if (motorsActive && (millis() - lastValidCmdMs) > FAILSAFE_MS) {
    robotStop();
    Serial.println(F("ERR:TIMEOUT"));
  }
}
