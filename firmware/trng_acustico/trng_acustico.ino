// Firmware do TRNG acustico: ESP32 + MAX9814 no pino 34 (ADC1).
// Cada byte enviado pela serial (250000 baud) e formado pelo LSB de 8 leituras
// consecutivas do ADC (12 bits, atenuacao 11 dB); o primeiro LSB lido e o bit 0 do byte.
// Nenhum extrator ou hash e aplicado: o fluxo e o LSB cru. O envio e BINARIO (Serial.write),
// portanto o coletor deve ser executado com --formato binario.
#define MIC_PIN 34
#define DURATION_MS 1000

void setup() {
  Serial.begin(250000);            // Alta velocidade de comunicação
  analogReadResolution(12);        // 12 bits (0–4095)
  analogSetAttenuation(ADC_11db);  // Faixa até 3.3V
  delay(1000);                     // Estabiliza comunicação serial
}


#define read_bit() (analogRead(MIC_PIN) & 0x01)

void loop() {
  char byte = 0;

  byte = read_bit();
  byte |= read_bit() << 1;
  byte |= read_bit() << 2;
  byte |= read_bit() << 3;
  byte |= read_bit() << 4;
  byte |= read_bit() << 5;
  byte |= read_bit() << 6;
  byte |= read_bit() << 7;
  Serial.write(byte);
}
