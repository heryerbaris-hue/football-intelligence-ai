                    )
                    detail_cols[1].metric(
                        "Deplasman beklenen gol (λ)",
                        f'{result["lambda_away"]:.2f}'
                    )

                    home_sample = ld[ld["home_team"] == home]
                    away_sample = ld[ld["away_team"] == away]
                    st.write(
                        f"**Veri örneklemi:** {home} için "
                        f"{len(home_sample)} iç saha maçı; {away} için "
                        f"{len(away_sample)} deplasman maçı."
                    )

                    if len(home_sample) < 5 or len(away_sample) < 5:
                        st.warning(
                            "Takımlardan en az biri için 5'ten az maç verisi "
                            "var. Bu nedenle olasılıklar çok oynak olabilir."
                        )

                    st.caption(
                        "Bu model geçmiş gol ortalamalarına dayanır. "
                        "Kesin sonuç veya garanti tahmin değildir."
                    )

                except Exception as error:
                    st.error(f"Analiz yapılamadı: {error}")


elif page == "Veri Kayıtları":

    st.subheader("Kayıtlı maçlar")

    if data.empty:
        st.info("Henüz kayıt yok.")

    else:
        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )
