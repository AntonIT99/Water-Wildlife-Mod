package com.wolffsmod.waterwildlife.client;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumNews;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.client.aquarium.AquariumScreen;
import com.wolffsmod.waterwildlife.client.aquarium.CubeRenderer;
import com.wolffsmod.waterwildlife.client.guide.GuideScreen;
import com.wolffsmod.waterwildlife.client.mesh.MeshModelFactory;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.guide.Journal;
import com.wolffsmod.waterwildlife.guide.LocalWaters;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import software.bernie.geckolib.loading.object.BakedModelFactory;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.MenuScreens;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.inventory.MenuAccess;
import net.minecraft.client.renderer.blockentity.BlockEntityRendererProvider;
import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.client.renderer.item.ItemProperties;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.MenuType;
import net.minecraft.world.item.Item;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.entity.BlockEntityType;

import java.util.List;

/** Client setup that both versions share. */
public final class WildlifeClient
{
    private WildlifeClient()
    {}

    /** Must run before the first resource load, so during mod construction. */
    public static void initialize()
    {
        BakedModelFactory.register(WaterWildlife.MOD_ID, new MeshModelFactory());
    }

    public static void registerRenderers(RendererSink sink)
    {
        sink.register(WildlifeEntities.EUROPEAN_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_perch")));
        sink.register(WildlifeEntities.SADDLED_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("saddled_seabream")));
        sink.register(WildlifeEntities.TWO_BANDED_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("two_banded_seabream")));
        sink.register(WildlifeEntities.NORTHERN_PIKE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("northern_pike")));
        sink.register(WildlifeEntities.COMMON_ROACH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_roach")));
        sink.register(WildlifeEntities.MEDITERRANEAN_DAMSELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_damselfish")));
        sink.register(WildlifeEntities.MEDITERRANEAN_RAINBOW_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_rainbow_wrasse")));
        sink.register(WildlifeEntities.SALEMA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("salema")));
        sink.register(WildlifeEntities.DUSKY_GROUPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dusky_grouper")));
        sink.register(WildlifeEntities.YELLOWMOUTH_BARRACUDA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellowmouth_barracuda")));
        sink.register(WildlifeEntities.RED_SCORPIONFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_scorpionfish")));
        sink.register(WildlifeEntities.MEDITERRANEAN_MORAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_moray")));
        sink.register(WildlifeEntities.COMMON_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_octopus")));
        sink.register(WildlifeEntities.ORNATE_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ornate_wrasse")));
        sink.register(WildlifeEntities.PAINTED_COMBER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("painted_comber")));
        sink.register(WildlifeEntities.STRIPED_RED_MULLET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("striped_red_mullet")));
        sink.register(WildlifeEntities.SWALLOWTAIL_SEAPERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("swallowtail_seaperch")));
        sink.register(WildlifeEntities.OCELLARIS_CLOWNFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ocellaris_clownfish")));
        sink.register(WildlifeEntities.REGAL_BLUE_TANG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("regal_blue_tang")));
        sink.register(WildlifeEntities.MOORISH_IDOL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("moorish_idol")));
        sink.register(WildlifeEntities.EMPEROR_ANGELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("emperor_angelfish")));
        sink.register(WildlifeEntities.BULLETHEAD_PARROTFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bullethead_parrotfish")));
        sink.register(WildlifeEntities.RED_LIONFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_lionfish")));
        sink.register(WildlifeEntities.LARGEMOUTH_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("largemouth_bass")));
        sink.register(WildlifeEntities.PUMPKINSEED.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pumpkinseed")));
        sink.register(WildlifeEntities.CHANNEL_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("channel_catfish")));
        sink.register(WildlifeEntities.RAINBOW_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rainbow_trout")));
        sink.register(WildlifeEntities.LONGNOSE_GAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("longnose_gar")));
        sink.register(WildlifeEntities.GOLDEN_SHINER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_shiner")));
        sink.register(WildlifeEntities.NEON_TETRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("neon_tetra")));
        sink.register(WildlifeEntities.FRESHWATER_ANGELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("freshwater_angelfish")));
        sink.register(WildlifeEntities.RED_BELLIED_PIRANHA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_bellied_piranha")));
        sink.register(WildlifeEntities.TAMBAQUI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tambaqui")));
        sink.register(WildlifeEntities.REDTAIL_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("redtail_catfish")));
        sink.register(WildlifeEntities.ARAPAIMA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("arapaima")));
        sink.register(WildlifeEntities.ATLANTIC_MACKEREL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_mackerel")));
        sink.register(WildlifeEntities.ATLANTIC_HERRING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_herring")));
        sink.register(WildlifeEntities.HADDOCK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("haddock")));
        sink.register(WildlifeEntities.CUCKOO_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cuckoo_wrasse")));
        sink.register(WildlifeEntities.EUROPEAN_SEABASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_seabass")));
        sink.register(WildlifeEntities.POLLACK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pollack")));
        sink.register(WildlifeEntities.SEA_GOLDIE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sea_goldie")));
        sink.register(WildlifeEntities.POWDER_BLUE_TANG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("powder_blue_tang")));
        sink.register(WildlifeEntities.COMMON_BLUESTRIPE_SNAPPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_bluestripe_snapper")));
        sink.register(WildlifeEntities.ORIENTAL_SWEETLIPS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("oriental_sweetlips")));
        sink.register(WildlifeEntities.CORAL_HIND.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("coral_hind")));
        sink.register(WildlifeEntities.DASH_AND_DOT_GOATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dash_and_dot_goatfish")));
        sink.register(WildlifeEntities.GARIBALDI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("garibaldi")));
        sink.register(WildlifeEntities.CALIFORNIA_SHEEPHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("california_sheephead")));
        sink.register(WildlifeEntities.COPPER_ROCKFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("copper_rockfish")));
        sink.register(WildlifeEntities.LINGCOD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lingcod")));
        sink.register(WildlifeEntities.YELLOWFIN_TUNA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellowfin_tuna")));
        sink.register(WildlifeEntities.AYU.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ayu")));
        sink.register(WildlifeEntities.POND_LOACH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pond_loach")));
        sink.register(WildlifeEntities.AMUR_CARP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("amur_carp")));
        sink.register(WildlifeEntities.CHINESE_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinese_perch")));
        sink.register(WildlifeEntities.ZEBRAFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("zebrafish")));
        sink.register(WildlifeEntities.GOLDEN_MAHSEER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_mahseer")));
        sink.register(WildlifeEntities.BROWN_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brown_trout")));
        sink.register(WildlifeEntities.GUDGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("gudgeon")));
        sink.register(WildlifeEntities.TENCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tench")));
        sink.register(WildlifeEntities.COMMON_BREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_bream")));
        sink.register(WildlifeEntities.ZANDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("zander")));
        sink.register(WildlifeEntities.WELS_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("wels_catfish")));
        sink.register(WildlifeEntities.NILE_TILAPIA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("nile_tilapia")));
        sink.register(WildlifeEntities.AFRICAN_TIGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("african_tigerfish")));
        sink.register(WildlifeEntities.NILE_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("nile_perch")));
        sink.register(WildlifeEntities.AFRICAN_SHARPTOOTH_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("african_sharptooth_catfish")));
        sink.register(WildlifeEntities.AFRICAN_JEWELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("african_jewelfish")));
        sink.register(WildlifeEntities.ELEPHANTNOSE_FISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("elephantnose_fish")));
        sink.register(WildlifeEntities.RED_SEA_CLOWNFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_sea_clownfish")));
        sink.register(WildlifeEntities.BLUECHEEK_BUTTERFLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluecheek_butterflyfish")));
        sink.register(WildlifeEntities.SOHAL_SURGEONFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sohal_surgeonfish")));
        sink.register(WildlifeEntities.RED_SEA_PICASSO_TRIGGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_sea_picasso_triggerfish")));
        sink.register(WildlifeEntities.KLUNZINGERS_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("klunzingers_wrasse")));
        sink.register(WildlifeEntities.INDIAN_OCEAN_CROCODILEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("indian_ocean_crocodilefish")));
        sink.register(WildlifeEntities.EUROPEAN_PLAICE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_plaice")));
        sink.register(WildlifeEntities.SMALL_SPOTTED_CATSHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("small_spotted_catshark")));
        sink.register(WildlifeEntities.ATLANTIC_WOLFFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_wolffish")));
        sink.register(WildlifeEntities.GARFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("garfish")));
        sink.register(WildlifeEntities.LUMPFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lumpfish")));
        sink.register(WildlifeEntities.LESSER_SAND_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lesser_sand_eel")));
        sink.register(WildlifeEntities.MURRAY_COD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("murray_cod")));
        sink.register(WildlifeEntities.GOLDEN_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_perch")));
        sink.register(WildlifeEntities.MURRAY_RIVER_RAINBOWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("murray_river_rainbowfish")));
        sink.register(WildlifeEntities.AUSTRALIAN_LUNGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("australian_lungfish")));
        sink.register(WildlifeEntities.EEL_TAILED_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("eel_tailed_catfish")));
        sink.register(WildlifeEntities.BARRAMUNDI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("barramundi")));
        sink.register(WildlifeEntities.BROOK_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brook_trout")));
        sink.register(WildlifeEntities.TOPMOUTH_GUDGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("topmouth_gudgeon")));
        sink.register(WildlifeEntities.LAKE_CONSTANCE_WHITEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lake_constance_whitefish")));
        sink.register(WildlifeEntities.EUROPEAN_CHUB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_chub")));
        sink.register(WildlifeEntities.COMMON_DACE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_dace")));
        sink.register(WildlifeEntities.RUFFE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ruffe")));
        sink.register(WildlifeEntities.COMMON_RUDD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_rudd")));
        sink.register(WildlifeEntities.LAKE_CHAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lake_char")));
        sink.register(WildlifeEntities.HUMPHEAD_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("humphead_wrasse")));
        sink.register(WildlifeEntities.GIANT_TREVALLY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_trevally")));
        sink.register(WildlifeEntities.LONGSPINE_PORCUPINEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("longspine_porcupinefish")));
        sink.register(WildlifeEntities.RIBBON_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ribbon_eel")));
        sink.register(WildlifeEntities.MAHI_MAHI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mahi_mahi")));
        sink.register(WildlifeEntities.SPOTTED_GARDEN_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_garden_eel")));
        sink.register(WildlifeEntities.GUPPY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("guppy")));
        sink.register(WildlifeEntities.BRONZE_CORYDORAS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bronze_corydoras")));
        sink.register(WildlifeEntities.BLUE_DISCUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_discus")));
        sink.register(WildlifeEntities.SIAMESE_FIGHTING_FISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("siamese_fighting_fish")));
        sink.register(WildlifeEntities.TIGER_BARB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tiger_barb")));
        sink.register(WildlifeEntities.HARLEQUIN_RASBORA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("harlequin_rasbora")));
        sink.register(WildlifeEntities.CLOWN_LOACH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("clown_loach")));
        sink.register(WildlifeEntities.DWARF_GOURAMI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dwarf_gourami")));
        sink.register(WildlifeEntities.GOLDFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("goldfish")));
        sink.register(WildlifeEntities.ANTARCTIC_SILVERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_silverfish")));
        sink.register(WildlifeEntities.ANTARCTIC_TOOTHFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_toothfish")));
        sink.register(WildlifeEntities.BLACKFIN_ICEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blackfin_icefish")));
        sink.register(WildlifeEntities.EMERALD_ROCKCOD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("emerald_rockcod")));
        sink.register(WildlifeEntities.POLAR_COD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("polar_cod")));
        sink.register(WildlifeEntities.GREENLAND_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("greenland_shark")));
        sink.register(WildlifeEntities.SHORTHORN_SCULPIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("shorthorn_sculpin")));
        sink.register(WildlifeEntities.ATLANTIC_COD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_cod")));
        sink.register(WildlifeEntities.JAPANESE_HORSE_MACKEREL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("japanese_horse_mackerel")));
        sink.register(WildlifeEntities.RED_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_seabream")));
        sink.register(WildlifeEntities.JAPANESE_AMBERJACK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("japanese_amberjack")));
        sink.register(WildlifeEntities.ASIAN_SHEEPSHEAD_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("asian_sheepshead_wrasse")));
        sink.register(WildlifeEntities.TIGER_PUFFERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tiger_pufferfish")));
        sink.register(WildlifeEntities.PACIFIC_SARDINE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_sardine")));
        sink.register(WildlifeEntities.OLD_WIFE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("old_wife")));
        sink.register(WildlifeEntities.EASTERN_BLUE_GROPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("eastern_blue_groper")));
        sink.register(WildlifeEntities.PORT_JACKSON_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("port_jackson_shark")));
        sink.register(WildlifeEntities.AUSTRALIAN_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("australian_salmon")));
        sink.register(WildlifeEntities.SPOTTED_LANTERNFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_lanternfish")));
        sink.register(WildlifeEntities.SLOANES_VIPERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sloanes_viperfish")));
        sink.register(WildlifeEntities.HUMPBACK_ANGLERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("humpback_anglerfish")));
        sink.register(WildlifeEntities.GULPER_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("gulper_eel")));
        sink.register(WildlifeEntities.TRIPODFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tripodfish")));
        sink.register(WildlifeEntities.ABYSSAL_GRENADIER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("abyssal_grenadier")));
        sink.register(WildlifeEntities.SOCKEYE_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sockeye_salmon")));
        sink.register(WildlifeEntities.BULL_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bull_trout")));
        sink.register(WildlifeEntities.WHITE_STURGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("white_sturgeon")));
        sink.register(WildlifeEntities.SIBERIAN_TAIMEN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("siberian_taimen")));
        sink.register(WildlifeEntities.ARCTIC_GRAYLING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("arctic_grayling")));
        sink.register(WildlifeEntities.SIBERIAN_STURGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("siberian_sturgeon")));
        sink.register(WildlifeEntities.REDSIDE_SHINER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("redside_shiner")));
        sink.register(WildlifeEntities.ELECTRIC_YELLOW_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("electric_yellow_cichlid")));
        sink.register(WildlifeEntities.ZEBRA_MBUNA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("zebra_mbuna")));
        sink.register(WildlifeEntities.VENUSTUS_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("venustus_cichlid")));
        sink.register(WildlifeEntities.FRONTOSA_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("frontosa_cichlid")));
        sink.register(WildlifeEntities.SHORE_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("shore_crab")));
        sink.register(WildlifeEntities.VEILED_ANGLEMOUTH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("veiled_anglemouth")));
        sink.register(WildlifeEntities.PERUVIAN_ANCHOVETA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("peruvian_anchoveta")));
        sink.register(WildlifeEntities.ALASKA_POLLOCK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("alaska_pollock")));
        sink.register(WildlifeEntities.SKIPJACK_TUNA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("skipjack_tuna")));
        sink.register(WildlifeEntities.FLATHEAD_GREY_MULLET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("flathead_grey_mullet")));
        sink.register(WildlifeEntities.LARGEHEAD_HAIRTAIL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("largehead_hairtail")));
        sink.register(WildlifeEntities.THREE_SPINED_STICKLEBACK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("three_spined_stickleback")));
        sink.register(WildlifeEntities.WESTERN_MOSQUITOFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("western_mosquitofish")));
        sink.register(WildlifeEntities.GRASS_CARP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("grass_carp")));
        sink.register(WildlifeEntities.SILVER_CARP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("silver_carp")));
        sink.register(WildlifeEntities.COMMON_BLEAK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_bleak")));
        sink.register(WildlifeEntities.LOGGERHEAD_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("loggerhead_turtle")));
        sink.register(WildlifeEntities.GREY_REEF_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("grey_reef_shark")));
        sink.register(WildlifeEntities.MOON_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("moon_jellyfish")));
        sink.register(WildlifeEntities.MAUVE_STINGER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mauve_stinger")));
        sink.register(WildlifeEntities.BARREL_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("barrel_jellyfish")));
        sink.register(WildlifeEntities.FRIED_EGG_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("fried_egg_jellyfish")));
        sink.register(WildlifeEntities.COMPASS_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("compass_jellyfish")));
        sink.register(WildlifeEntities.LIONS_MANE_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lions_mane_jellyfish")));
        sink.register(WildlifeEntities.AUSTRALIAN_BOX_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("australian_box_jellyfish")));
        sink.register(WildlifeEntities.PORTUGUESE_MAN_O_WAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("portuguese_man_o_war")));
        sink.register(WildlifeEntities.GILTHEAD_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("gilthead_seabream")));
        sink.register(WildlifeEntities.EAST_ATLANTIC_PEACOCK_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("east_atlantic_peacock_wrasse")));
        sink.register(WildlifeEntities.CARDINALFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cardinalfish")));
        sink.register(WildlifeEntities.BIG_SCALE_SAND_SMELT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("big_scale_sand_smelt")));
        sink.register(WildlifeEntities.BLACK_FACED_BLENNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_faced_blenny")));
        sink.register(WildlifeEntities.WIDE_EYED_FLOUNDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("wide_eyed_flounder")));
        sink.register(WildlifeEntities.SERGEANT_MAJOR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sergeant_major")));
        sink.register(WildlifeEntities.GREAT_BARRACUDA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_barracuda")));
        sink.register(WildlifeEntities.ATLANTIC_TARPON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_tarpon")));
        sink.register(WildlifeEntities.QUEEN_ANGELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("queen_angelfish")));
        sink.register(WildlifeEntities.BARBERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("barberfish")));
        sink.register(WildlifeEntities.LEOPARD_GROUPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("leopard_grouper")));
        sink.register(WildlifeEntities.MEXICAN_HOGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mexican_hogfish")));
        sink.register(WildlifeEntities.PACIFIC_HERRING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_herring")));
        sink.register(WildlifeEntities.PACIFIC_HALIBUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_halibut")));
        sink.register(WildlifeEntities.BLIND_CAVE_TETRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blind_cave_tetra")));
        sink.register(WildlifeEntities.NORTHERN_CAVEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("northern_cavefish")));
        sink.register(WildlifeEntities.CONGO_BLIND_BARB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("congo_blind_barb")));
        sink.register(WildlifeEntities.EUROPEAN_CAVE_LOACH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_cave_loach")));
        sink.register(WildlifeEntities.HORNED_GOLDEN_LINE_BARBEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("horned_golden_line_barbel")));
        sink.register(WildlifeEntities.PNAR_MAHSEER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pnar_mahseer")));
        sink.register(WildlifeEntities.COMMON_GALAXIAS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_galaxias")));
        sink.register(WildlifeEntities.CREOLE_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("creole_perch")));
        sink.register(WildlifeEntities.TRAHIRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("trahira")));
        sink.register(WildlifeEntities.GOLDEN_DORADO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_dorado")));
        sink.register(WildlifeEntities.BLOODFIN_TETRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bloodfin_tetra")));
        sink.register(WildlifeEntities.SHORT_FINNED_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("short_finned_eel")));
        sink.register(WildlifeEntities.EASTERN_RAINBOWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("eastern_rainbowfish")));
        sink.register(WildlifeEntities.DESERT_PUPFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("desert_pupfish")));
        sink.register(WildlifeEntities.COLORADO_PIKEMINNOW.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("colorado_pikeminnow")));
        sink.register(WildlifeEntities.RAZORBACK_SUCKER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("razorback_sucker")));
        sink.register(WildlifeEntities.GOLIATH_TIGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("goliath_tigerfish")));
        sink.register(WildlifeEntities.LARGEMOUTH_YELLOWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("largemouth_yellowfish")));
        sink.register(WildlifeEntities.VUNDU.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("vundu")));
        sink.register(WildlifeEntities.ROSY_BARB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rosy_barb")));
        sink.register(WildlifeEntities.GOONCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("goonch")));
        sink.register(WildlifeEntities.CONGO_TETRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("congo_tetra")));
        sink.register(WildlifeEntities.UPSIDE_DOWN_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("upside_down_catfish")));
        sink.register(WildlifeEntities.CHUBBYHEAD_BARB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chubbyhead_barb")));
        sink.register(WildlifeEntities.BLUE_WHALE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_whale")));
        sink.register(WildlifeEntities.SPERM_WHALE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sperm_whale")));
        sink.register(WildlifeEntities.WHALE_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("whale_shark")));
        sink.register(WildlifeEntities.GREAT_WHITE_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_white_shark")));
        sink.register(WildlifeEntities.TIGER_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tiger_shark")));
        sink.register(WildlifeEntities.GREAT_HAMMERHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_hammerhead")));
        sink.register(WildlifeEntities.BULL_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bull_shark")));
        sink.register(WildlifeEntities.BLUE_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_shark")));
        sink.register(WildlifeEntities.ARABIAN_KILLIFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("arabian_killifish")));
        sink.register(WildlifeEntities.MANGAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mangar")));
        sink.register(WildlifeEntities.MEDAKA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("medaka")));
        sink.register(WildlifeEntities.BLOTCHED_SNAKEHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blotched_snakehead")));
        sink.register(WildlifeEntities.SAILFIN_MOLLY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sailfin_molly")));
        sink.register(WildlifeEntities.ALLIGATOR_GAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("alligator_gar")));
        sink.register(WildlifeEntities.MARBLED_LUNGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("marbled_lungfish")));
        sink.register(WildlifeEntities.CAPELIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("capelin")));
        sink.register(WildlifeEntities.PACIFIC_COD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_cod")));
        sink.register(WildlifeEntities.SKINNYCHEEK_LANTERNFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("skinnycheek_lanternfish")));
        sink.register(WildlifeEntities.COMMON_JACK_MACKEREL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_jack_mackerel")));
        sink.register(WildlifeEntities.FRENCH_ANGELFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("french_angelfish")));
        sink.register(WildlifeEntities.STOPLIGHT_PARROTFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("stoplight_parrotfish")));
        sink.register(WildlifeEntities.ATLANTIC_BLUE_TANG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_blue_tang")));
        sink.register(WildlifeEntities.YELLOWTAIL_SNAPPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellowtail_snapper")));
        sink.register(WildlifeEntities.NASSAU_GROUPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("nassau_grouper")));
        sink.register(WildlifeEntities.GREEN_MORAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("green_moray")));
        sink.register(WildlifeEntities.SOUTHERN_STINGRAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("southern_stingray")));
        sink.register(WildlifeEntities.COMMON_STINGRAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_stingray")));
        sink.register(WildlifeEntities.BLUESPOTTED_RIBBONTAIL_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluespotted_ribbontail_ray")));
        sink.register(WildlifeEntities.OCELLATE_RIVER_STINGRAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ocellate_river_stingray")));
        sink.register(WildlifeEntities.BLACKTIP_REEF_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blacktip_reef_shark")));
        sink.register(WildlifeEntities.NURSE_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("nurse_shark")));
        sink.register(WildlifeEntities.SHORTFIN_MAKO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("shortfin_mako")));
        sink.register(WildlifeEntities.CRUCIAN_CARP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("crucian_carp")));
        sink.register(WildlifeEntities.EUROPEAN_BITTERLING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_bitterling")));
        sink.register(WildlifeEntities.EUROPEAN_WEATHERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_weatherfish")));
        sink.register(WildlifeEntities.COMMON_BARBEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_barbel")));
        sink.register(WildlifeEntities.EURASIAN_MINNOW.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("eurasian_minnow")));
        sink.register(WildlifeEntities.BURBOT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("burbot")));
        sink.register(WildlifeEntities.WHITE_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("white_seabream")));
        sink.register(WildlifeEntities.BOGUE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bogue")));
        sink.register(WildlifeEntities.BROWN_MEAGRE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brown_meagre")));
        sink.register(WildlifeEntities.COMMON_DENTEX.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_dentex")));
        sink.register(WildlifeEntities.JOHN_DORY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("john_dory")));
        sink.register(WildlifeEntities.GREATER_WEEVER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("greater_weever")));
        sink.register(WildlifeEntities.ATLANTIC_MENHADEN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_menhaden")));
        sink.register(WildlifeEntities.STRIPED_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("striped_bass")));
        sink.register(WildlifeEntities.BLUEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluefish")));
        sink.register(WildlifeEntities.BLACK_SEA_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_sea_bass")));
        sink.register(WildlifeEntities.TAUTOG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tautog")));
        sink.register(WildlifeEntities.ATLANTIC_BLUEFIN_TUNA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_bluefin_tuna")));
        sink.register(WildlifeEntities.GIANT_PACIFIC_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_pacific_octopus")));
        sink.register(WildlifeEntities.WOLF_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("wolf_eel")));
        sink.register(WildlifeEntities.LEOPARD_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("leopard_shark")));
        sink.register(WildlifeEntities.KELP_GREENLING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("kelp_greenling")));
        sink.register(WildlifeEntities.KELP_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("kelp_bass")));
        sink.register(WildlifeEntities.BLACKSMITH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blacksmith")));
        sink.register(WildlifeEntities.LONG_SNOUTED_SEAHORSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("long_snouted_seahorse")));
        sink.register(WildlifeEntities.COMMON_CUTTLEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_cuttlefish")));
        sink.register(WildlifeEntities.EUROPEAN_ANCHOVY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_anchovy")));
        sink.register(WildlifeEntities.ATLANTIC_BONITO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_bonito")));
        sink.register(WildlifeEntities.TURBOT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("turbot")));
        sink.register(WildlifeEntities.ROUND_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("round_goby")));
        sink.register(WildlifeEntities.SPINY_DOGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spiny_dogfish")));
        sink.register(WildlifeEntities.BELUGA_STURGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("beluga_sturgeon")));
        sink.register(WildlifeEntities.EUROPEAN_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_eel")));
        sink.register(WildlifeEntities.EUROPEAN_GRAYLING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_grayling")));
        sink.register(WildlifeEntities.ASP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("asp")));
        sink.register(WildlifeEntities.COMMON_NASE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_nase")));
        sink.register(WildlifeEntities.EUROPEAN_BULLHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_bullhead")));
        sink.register(WildlifeEntities.HUCHEN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("huchen")));
        sink.register(WildlifeEntities.BLUEGILL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluegill")));
        sink.register(WildlifeEntities.SMALLMOUTH_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("smallmouth_bass")));
        sink.register(WildlifeEntities.YELLOW_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_perch")));
        sink.register(WildlifeEntities.WALLEYE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("walleye")));
        sink.register(WildlifeEntities.MUSKELLUNGE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("muskellunge")));
        sink.register(WildlifeEntities.BOWFIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bowfin")));
        sink.register(WildlifeEntities.AMERICAN_PADDLEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("american_paddlefish")));
        sink.register(WildlifeEntities.CUTTHROAT_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cutthroat_trout")));
        sink.register(WildlifeEntities.ELECTRIC_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("electric_eel")));
        sink.register(WildlifeEntities.OSCAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("oscar")));
        sink.register(WildlifeEntities.SILVER_AROWANA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("silver_arowana")));
        sink.register(WildlifeEntities.PAYARA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("payara")));
        sink.register(WildlifeEntities.MARBLED_HATCHETFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("marbled_hatchetfish")));
        sink.register(WildlifeEntities.BANDED_ARCHERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("banded_archerfish")));
        sink.register(WildlifeEntities.GIANT_SNAKEHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_snakehead")));
        sink.register(WildlifeEntities.MEKONG_GIANT_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mekong_giant_catfish")));
        sink.register(WildlifeEntities.PEARL_GOURAMI.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pearl_gourami")));
        sink.register(WildlifeEntities.KRIBENSIS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("kribensis")));
        sink.register(WildlifeEntities.LONGFIN_BANNERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("longfin_bannerfish")));
        sink.register(WildlifeEntities.MANDARINFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mandarinfish")));
        sink.register(WildlifeEntities.YELLOW_TANG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_tang")));
        sink.register(WildlifeEntities.CLOWN_TRIGGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("clown_triggerfish")));
        sink.register(WildlifeEntities.COPPERBAND_BUTTERFLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("copperband_butterflyfish")));
        sink.register(WildlifeEntities.FOXFACE_RABBITFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("foxface_rabbitfish")));
        sink.register(WildlifeEntities.BLUESTREAK_CLEANER_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluestreak_cleaner_wrasse")));
        sink.register(WildlifeEntities.BANGGAI_CARDINALFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("banggai_cardinalfish")));
        sink.register(WildlifeEntities.BLUE_GREEN_CHROMIS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_green_chromis")));
        sink.register(WildlifeEntities.YELLOW_BOXFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_boxfish")));
        sink.register(WildlifeEntities.CHINESE_TRUMPETFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinese_trumpetfish")));
        sink.register(WildlifeEntities.GIANT_MORAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_moray")));
        sink.register(WildlifeEntities.LONGFIN_BATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("longfin_batfish")));
        sink.register(WildlifeEntities.REEF_STONEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("reef_stonefish")));
        sink.register(WildlifeEntities.WHITETIP_REEF_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("whitetip_reef_shark")));
        sink.register(WildlifeEntities.GREEN_SEA_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("green_sea_turtle")));
        sink.register(WildlifeEntities.WEST_INDIAN_OCEAN_COELACANTH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("west_indian_ocean_coelacanth")));
        sink.register(WildlifeEntities.QUEEN_TRIGGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("queen_triggerfish")));
        sink.register(WildlifeEntities.ROYAL_GRAMMA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("royal_gramma")));
        sink.register(WildlifeEntities.FOUREYE_BUTTERFLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("foureye_butterflyfish")));
        sink.register(WildlifeEntities.SPOTTED_EAGLE_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_eagle_ray")));
        sink.register(WildlifeEntities.HOGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("hogfish")));
        sink.register(WildlifeEntities.FRENCH_GRUNT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("french_grunt")));
        sink.register(WildlifeEntities.GIANT_MANTA_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_manta_ray")));
        sink.register(WildlifeEntities.EUROPEAN_CONGER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_conger")));
        sink.register(WildlifeEntities.BALLAN_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ballan_wrasse")));
        sink.register(WildlifeEntities.TUB_GURNARD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tub_gurnard")));
        sink.register(WildlifeEntities.MONKFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("monkfish")));
        sink.register(WildlifeEntities.THORNBACK_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("thornback_ray")));
        sink.register(WildlifeEntities.BASKING_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("basking_shark")));
        sink.register(WildlifeEntities.WHITING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("whiting")));
        sink.register(WildlifeEntities.EUROPEAN_HAKE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_hake")));
        sink.register(WildlifeEntities.GREATER_AMBERJACK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("greater_amberjack")));
        sink.register(WildlifeEntities.BLACK_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_seabream")));
        sink.register(WildlifeEntities.OCEAN_SUNFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ocean_sunfish")));
        sink.register(WildlifeEntities.ATLANTIC_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_salmon")));
        sink.register(WildlifeEntities.CHINOOK_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinook_salmon")));
        sink.register(WildlifeEntities.BLACK_ROCKFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_rockfish")));
        sink.register(WildlifeEntities.AUSTRALASIAN_SNAPPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("australasian_snapper")));
        sink.register(WildlifeEntities.MACKEREL_ICEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mackerel_icefish")));
        sink.register(WildlifeEntities.EDIBLE_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("edible_crab")));
        sink.register(WildlifeEntities.SWORDFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("swordfish")));
        sink.register(WildlifeEntities.INDO_PACIFIC_SAILFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("indo_pacific_sailfish")));
        sink.register(WildlifeEntities.ATLANTIC_HALIBUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_halibut")));
        sink.register(WildlifeEntities.ORCA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("orca")));
        sink.register(WildlifeEntities.GIANT_CUTTLEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_cuttlefish")));
        sink.register(WildlifeEntities.ROOSTERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("roosterfish")));
        sink.register(WildlifeEntities.HAWKSBILL_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("hawksbill_turtle")));
        sink.register(WildlifeEntities.SHARPSNOUT_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sharpsnout_seabream")));
        sink.register(WildlifeEntities.CHUM_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chum_salmon")));
        sink.register(WildlifeEntities.CANARY_ROCKFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("canary_rockfish")));
        sink.register(WildlifeEntities.BAT_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bat_ray")));
        sink.register(WildlifeEntities.COBIA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cobia")));
        sink.register(WildlifeEntities.DUNGENESS_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dungeness_crab")));
        sink.register(WildlifeEntities.ARCTIC_CHAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("arctic_char")));
        sink.register(WildlifeEntities.BELUGA_WHALE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("beluga_whale")));
        sink.register(WildlifeEntities.NARWHAL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("narwhal")));
        sink.register(WildlifeEntities.HUMPBACK_WHALE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("humpback_whale")));
        sink.register(WildlifeEntities.WEEDY_SEADRAGON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("weedy_seadragon")));
        sink.register(WildlifeEntities.BLACK_CRAPPIE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_crappie")));
        sink.register(WildlifeEntities.LAKE_STURGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("lake_sturgeon")));
        sink.register(WildlifeEntities.CARDINAL_TETRA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cardinal_tetra")));
        sink.register(WildlifeEntities.ELECTRIC_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("electric_catfish")));
        sink.register(WildlifeEntities.AFRICAN_BUTTERFLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("african_butterflyfish")));
        sink.register(WildlifeEntities.GIANT_FRESHWATER_STINGRAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_freshwater_stingray")));
        sink.register(WildlifeEntities.ROHU.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rohu")));
        sink.register(WildlifeEntities.JAPANESE_EEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("japanese_eel")));
        sink.register(WildlifeEntities.SPOTTED_SARATOGA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_saratoga")));
        sink.register(WildlifeEntities.SOOTY_GRUNTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sooty_grunter")));
        sink.register(WildlifeEntities.GREATER_BLUE_RINGED_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("greater_blue_ringed_octopus")));
        sink.register(WildlifeEntities.BOTTLENOSE_DOLPHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bottlenose_dolphin")));
        sink.register(WildlifeEntities.BALA_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bala_shark")));
        sink.register(WildlifeEntities.EMPEROR_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("emperor_cichlid")));
        sink.register(WildlifeEntities.CUCKOO_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("cuckoo_catfish")));
        sink.register(WildlifeEntities.PRINCESS_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("princess_cichlid")));
        sink.register(WildlifeEntities.WHITE_SPOTTED_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("white_spotted_cichlid")));
        sink.register(WildlifeEntities.SARDINE_CICHLID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sardine_cichlid")));
        sink.register(WildlifeEntities.AUSTRALIAN_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("australian_bass")));
        sink.register(WildlifeEntities.SILVER_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("silver_perch")));
        sink.register(WildlifeEntities.SPANGLED_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spangled_perch")));
        sink.register(WildlifeEntities.BOESEMANS_RAINBOWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("boesemans_rainbowfish")));
        sink.register(WildlifeEntities.PURPLE_SPOTTED_GUDGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("purple_spotted_gudgeon")));
        sink.register(WildlifeEntities.COHO_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("coho_salmon")));
        sink.register(WildlifeEntities.PINK_SALMON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pink_salmon")));
        sink.register(WildlifeEntities.HUMPBACK_CHUB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("humpback_chub")));
        sink.register(WildlifeEntities.GOLDEN_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_trout")));
        sink.register(WildlifeEntities.SACRAMENTO_PERCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sacramento_perch")));
        sink.register(WildlifeEntities.CHINESE_SUCKER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinese_sucker")));
        sink.register(WildlifeEntities.PARADISE_FISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("paradise_fish")));
        sink.register(WildlifeEntities.WHITE_CLOUD_MOUNTAIN_MINNOW.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("white_cloud_mountain_minnow")));
        sink.register(WildlifeEntities.YELLOWCHEEK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellowcheek")));
        sink.register(WildlifeEntities.YELLOW_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_catfish")));
        sink.register(WildlifeEntities.NOBLE_CRAYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("noble_crayfish")));
        sink.register(WildlifeEntities.COMMON_PRAWN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_prawn")));
        sink.register(WildlifeEntities.EUROPEAN_SQUID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_squid")));
        sink.register(WildlifeEntities.ALPINE_NEWT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("alpine_newt")));
        sink.register(WildlifeEntities.EUROPEAN_POND_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_pond_turtle")));
        sink.register(WildlifeEntities.RED_STARFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_starfish")));
        sink.register(WildlifeEntities.SOUTHERN_BLUE_DEVIL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("southern_blue_devil")));
        sink.register(WildlifeEntities.SENATOR_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("senator_wrasse")));
        sink.register(WildlifeEntities.SPOTTED_WOBBEGONG.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_wobbegong")));
        sink.register(WildlifeEntities.KING_GEORGE_WHITING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("king_george_whiting")));
        sink.register(WildlifeEntities.MADO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mado")));
        sink.register(WildlifeEntities.PINECONEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pineconefish")));
        sink.register(WildlifeEntities.BARRED_KNIFEJAW.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("barred_knifejaw")));
        sink.register(WildlifeEntities.PACIFIC_SAURY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_saury")));
        sink.register(WildlifeEntities.OLIVE_FLOUNDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("olive_flounder")));
        sink.register(WildlifeEntities.THREADSAIL_FILEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("threadsail_filefish")));
        sink.register(WildlifeEntities.DEVILS_HOLE_PUPFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("devils_hole_pupfish")));
        sink.register(WildlifeEntities.IPORANGA_BLIND_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("iporanga_blind_catfish")));
        sink.register(WildlifeEntities.SOMALI_CAVEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("somali_cavefish")));
        sink.register(WildlifeEntities.BLIND_GUDGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blind_gudgeon")));
        sink.register(WildlifeEntities.RIPON_BARBEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ripon_barbel")));
        sink.register(WildlifeEntities.NINGU.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ningu")));
        sink.register(WildlifeEntities.SOUTHERN_MOUTHBROODER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("southern_mouthbrooder")));
        sink.register(WildlifeEntities.SMALLMOUTH_YELLOWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("smallmouth_yellowfish")));
        sink.register(WildlifeEntities.ORANGE_RIVER_MUDFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("orange_river_mudfish")));
        sink.register(WildlifeEntities.ROCK_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rock_catfish")));
        sink.register(WildlifeEntities.SNOW_TROUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("snow_trout")));
        sink.register(WildlifeEntities.SUCKER_HEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sucker_head")));
        sink.register(WildlifeEntities.DWARF_SNAKEHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dwarf_snakehead")));
        sink.register(WildlifeEntities.PEJERREY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pejerrey")));
        sink.register(WildlifeEntities.STREAKED_PROCHILOD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("streaked_prochilod")));
        sink.register(WildlifeEntities.SPOTTED_SORUBIM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spotted_sorubim")));
        sink.register(WildlifeEntities.CHANCHITO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chanchito")));
        sink.register(WildlifeEntities.ANTARCTIC_KRILL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_krill")));
        sink.register(WildlifeEntities.BLACK_ROCKCOD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_rockcod")));
        sink.register(WildlifeEntities.ANTARCTIC_SPINY_PLUNDERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_spiny_plunderfish")));
        sink.register(WildlifeEntities.ANTARCTIC_SEA_STAR.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_sea_star")));
        sink.register(WildlifeEntities.IDE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ide")));
        sink.register(WildlifeEntities.SPINED_LOACH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spined_loach")));
        sink.register(WildlifeEntities.SUNBLEAK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sunbleak")));
        sink.register(WildlifeEntities.SCHNEIDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("schneider")));
        sink.register(WildlifeEntities.ALLIS_SHAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("allis_shad")));
        sink.register(WildlifeEntities.GREAT_CRESTED_NEWT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_crested_newt")));
        sink.register(WildlifeEntities.EUROPEAN_FLOUNDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_flounder")));
        sink.register(WildlifeEntities.EUROPEAN_PILCHARD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_pilchard")));
        sink.register(WildlifeEntities.COMMON_DRAGONET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_dragonet")));
        sink.register(WildlifeEntities.COMMON_PANDORA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_pandora")));
        sink.register(WildlifeEntities.ATLANTIC_STARGAZER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_stargazer")));
        sink.register(WildlifeEntities.HARBOUR_PORPOISE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("harbour_porpoise")));
        sink.register(WildlifeEntities.LARGETOOTH_SAWFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("largetooth_sawfish")));
        sink.register(WildlifeEntities.SEA_LAMPREY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sea_lamprey")));
        sink.register(WildlifeEntities.ATLANTIC_HAGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_hagfish")));
        sink.register(WildlifeEntities.RABBIT_FISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rabbit_fish")));
        sink.register(WildlifeEntities.GIANT_OARFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_oarfish")));
        sink.register(WildlifeEntities.GOBLIN_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("goblin_shark")));
        sink.register(WildlifeEntities.FRILLED_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("frilled_shark")));
        sink.register(WildlifeEntities.COMMON_THRESHER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_thresher")));
        sink.register(WildlifeEntities.MEGAMOUTH_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("megamouth_shark")));
        sink.register(WildlifeEntities.BAIKAL_OILFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("baikal_oilfish")));
        sink.register(WildlifeEntities.LEAFY_SEADRAGON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("leafy_seadragon")));
        sink.register(WildlifeEntities.LIVE_SHARKSUCKER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("live_sharksucker")));
        sink.register(WildlifeEntities.OPAH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("opah")));
        sink.register(WildlifeEntities.EUROPEAN_LOBSTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_lobster")));
        sink.register(WildlifeEntities.EUROPEAN_SPINY_LOBSTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_spiny_lobster")));
        sink.register(WildlifeEntities.PURPLE_SEA_URCHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("purple_sea_urchin")));
        sink.register(WildlifeEntities.RED_SEA_URCHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_sea_urchin")));
        sink.register(WildlifeEntities.ANTARCTIC_SEA_URCHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("antarctic_sea_urchin")));
        sink.register(WildlifeEntities.TUBULAR_SEA_CUCUMBER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tubular_sea_cucumber")));
        sink.register(WildlifeEntities.CROWN_OF_THORNS_STARFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("crown_of_thorns_starfish")));
        sink.register(WildlifeEntities.ATLANTIC_HORSESHOE_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_horseshoe_crab")));
        sink.register(WildlifeEntities.COMMON_HERMIT_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_hermit_crab")));
        sink.register(WildlifeEntities.SNOW_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("snow_crab")));
        sink.register(WildlifeEntities.GIANT_ISOPOD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_isopod")));
        sink.register(WildlifeEntities.GREAT_SCALLOP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_scallop")));
        sink.register(WildlifeEntities.COMMON_CARP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_carp")));
        sink.register(WildlifeEntities.ATLANTIC_BLUE_MARLIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_blue_marlin")));
        sink.register(WildlifeEntities.BLOBFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blobfish")));
        sink.register(WildlifeEntities.PACIFIC_BARRELEYE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pacific_barreleye"), true));
        sink.register(WildlifeEntities.COMMON_SOLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_sole")));
        sink.register(WildlifeEntities.OCEANIC_WHITETIP_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("oceanic_whitetip_shark")));
        sink.register(WildlifeEntities.SAND_TIGER_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sand_tiger_shark")));
        sink.register(WildlifeEntities.ZEBRA_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("zebra_shark")));
        sink.register(WildlifeEntities.TROPICAL_TWO_WING_FLYINGFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tropical_two_wing_flyingfish")));
        sink.register(WildlifeEntities.PILOT_FISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pilot_fish")));
        sink.register(WildlifeEntities.NORTHERN_RED_SNAPPER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("northern_red_snapper")));
        sink.register(WildlifeEntities.COMMON_PLECO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_pleco")));
        sink.register(WildlifeEntities.WEST_INDIAN_MANATEE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("west_indian_manatee")));
        sink.register(WildlifeEntities.AMAZON_RIVER_DOLPHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("amazon_river_dolphin")));
        sink.register(WildlifeEntities.GANGES_RIVER_DOLPHIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ganges_river_dolphin")));
        sink.register(WildlifeEntities.CHINESE_GIANT_SALAMANDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinese_giant_salamander")));
        sink.register(WildlifeEntities.HELLBENDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("hellbender")));
        sink.register(WildlifeEntities.OLM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("olm")));
        sink.register(WildlifeEntities.CHINESE_SOFTSHELL_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chinese_softshell_turtle")));
        sink.register(WildlifeEntities.AFRICAN_SOFTSHELL_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("african_softshell_turtle")));
        sink.register(WildlifeEntities.ALLIGATOR_SNAPPING_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("alligator_snapping_turtle")));
        sink.register(WildlifeEntities.PIG_NOSED_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pig_nosed_turtle")));
        sink.register(WildlifeEntities.ARRAU_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("arrau_turtle")));
        sink.register(WildlifeEntities.CHAMBERED_NAUTILUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("chambered_nautilus")));
        sink.register(WildlifeEntities.GIANT_SQUID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_squid")));
        sink.register(WildlifeEntities.HUMBOLDT_SQUID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("humboldt_squid")));
        sink.register(WildlifeEntities.COLOSSAL_SQUID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("colossal_squid")));
        sink.register(WildlifeEntities.LEATHERBACK_TURTLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("leatherback_turtle")));
        sink.register(WildlifeEntities.VAMPIRE_SQUID.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("vampire_squid")));
        sink.register(WildlifeEntities.DUMBO_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("dumbo_octopus")));
        sink.register(WildlifeEntities.GREATER_ARGONAUT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("greater_argonaut")));
        sink.register(WildlifeEntities.MELON_COMB_JELLY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("melon_comb_jelly")));
        sink.register(WildlifeEntities.SEA_ANGEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sea_angel")));
        sink.register(WildlifeEntities.BLUE_SEA_DRAGON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_sea_dragon")));
        sink.register(WildlifeEntities.PYROSOME.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pyrosome")));
        sink.register(WildlifeEntities.YELLOW_BELLIED_SEA_SNAKE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_bellied_sea_snake")));
        sink.register(WildlifeEntities.YELLOW_LIPPED_SEA_KRAIT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("yellow_lipped_sea_krait")));
        sink.register(WildlifeEntities.STRIPED_EEL_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("striped_eel_catfish")));
        sink.register(WildlifeEntities.ASIAN_STINGING_CATFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("asian_stinging_catfish")));
        sink.register(WildlifeEntities.ROUGH_SKINNED_NEWT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rough_skinned_newt")));
        sink.register(WildlifeEntities.SILVER_CHEEKED_TOADFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("silver_cheeked_toadfish")));
        sink.register(WildlifeEntities.IRUKANDJI_JELLYFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("irukandji_jellyfish")));
        sink.register(WildlifeEntities.PEACOCK_MANTIS_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("peacock_mantis_shrimp")));
        sink.register(WildlifeEntities.SKUNK_CLEANER_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("skunk_cleaner_shrimp")));
        sink.register(WildlifeEntities.BANDED_CORAL_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("banded_coral_shrimp")));
        sink.register(WildlifeEntities.HARLEQUIN_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("harlequin_shrimp")));
        sink.register(WildlifeEntities.GIANT_TIGER_PRAWN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_tiger_prawn")));
        sink.register(WildlifeEntities.BROWN_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brown_shrimp")));
        sink.register(WildlifeEntities.NORWAY_LOBSTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("norway_lobster")));
        sink.register(WildlifeEntities.MEDITERRANEAN_SLIPPER_LOBSTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_slipper_lobster")));
        sink.register(WildlifeEntities.JAPANESE_SPIDER_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("japanese_spider_crab")));
        sink.register(WildlifeEntities.RED_KING_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_king_crab")));
        sink.register(WildlifeEntities.BLUE_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blue_crab")));
        sink.register(WildlifeEntities.GIANT_ANTARCTIC_SEA_SPIDER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_antarctic_sea_spider")));
        sink.register(WildlifeEntities.GEOGRAPHIC_CONE_SNAIL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("geographic_cone_snail")));
        sink.register(WildlifeEntities.TRITONS_TRUMPET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tritons_trumpet")));
        sink.register(WildlifeEntities.QUEEN_CONCH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("queen_conch")));
        sink.register(WildlifeEntities.COMMON_WHELK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_whelk")));
        sink.register(WildlifeEntities.ANNULAR_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("annular_seabream")));
        sink.register(WildlifeEntities.BLOTCHED_PICAREL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blotched_picarel")));
        sink.register(WildlifeEntities.SAND_STEENBRAS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sand_steenbras")));
        sink.register(WildlifeEntities.ZEBRA_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("zebra_seabream")));
        sink.register(WildlifeEntities.RED_PORGY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_porgy")));
        sink.register(WildlifeEntities.AXILLARY_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("axillary_seabream")));
        sink.register(WildlifeEntities.BLACKSPOT_SEABREAM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("blackspot_seabream")));
        sink.register(WildlifeEntities.OCELLATED_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ocellated_wrasse")));
        sink.register(WildlifeEntities.FIVE_SPOTTED_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("five_spotted_wrasse")));
        sink.register(WildlifeEntities.GREY_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("grey_wrasse")));
        sink.register(WildlifeEntities.GREEN_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("green_wrasse")));
        sink.register(WildlifeEntities.BROWN_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brown_wrasse")));
        sink.register(WildlifeEntities.PEARLY_RAZORFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pearly_razorfish")));
        sink.register(WildlifeEntities.TOMPOT_BLENNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tompot_blenny")));
        sink.register(WildlifeEntities.SPHINX_BLENNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sphinx_blenny")));
        sink.register(WildlifeEntities.RED_MOUTHED_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_mouthed_goby")));
        sink.register(WildlifeEntities.GIANT_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("giant_goby")));
        sink.register(WildlifeEntities.INCOGNITO_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("incognito_goby")));
        sink.register(WildlifeEntities.BROADNOSED_PIPEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("broadnosed_pipefish")));
        sink.register(WildlifeEntities.COMBER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("comber")));
        sink.register(WildlifeEntities.BLACK_SCORPIONFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_scorpionfish")));
        sink.register(WildlifeEntities.FORKBEARD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("forkbeard")));
        sink.register(WildlifeEntities.GREY_TRIGGERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("grey_triggerfish")));
        sink.register(WildlifeEntities.WRECKFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("wreckfish")));
        sink.register(WildlifeEntities.MARBLED_ELECTRIC_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("marbled_electric_ray")));
        sink.register(WildlifeEntities.COMMON_EAGLE_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("common_eagle_ray")));
        sink.register(WildlifeEntities.FLYING_GURNARD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("flying_gurnard")));
        sink.register(WildlifeEntities.ANGELSHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("angelshark")));
        sink.register(WildlifeEntities.THICKLIP_GREY_MULLET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("thicklip_grey_mullet")));
        sink.register(WildlifeEntities.GOLDEN_GREY_MULLET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("golden_grey_mullet")));
        sink.register(WildlifeEntities.LEERFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("leerfish")));
        sink.register(WildlifeEntities.LITTLE_TUNNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("little_tunny")));
        sink.register(WildlifeEntities.EUROPEAN_STURGEON.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_sturgeon")));
        sink.register(WildlifeEntities.RHONE_STREBER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rhone_streber")));
        sink.register(WildlifeEntities.MEDITERRANEAN_BARBEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_barbel")));
        sink.register(WildlifeEntities.SOUFFIA.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("souffia")));
        sink.register(WildlifeEntities.FRESHWATER_BLENNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("freshwater_blenny")));
        sink.register(WildlifeEntities.EUROPEAN_BROOK_LAMPREY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_brook_lamprey")));
        sink.register(WildlifeEntities.NINESPINE_STICKLEBACK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ninespine_stickleback")));
        sink.register(WildlifeEntities.EUROPEAN_SMELT.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("european_smelt")));
        sink.register(WildlifeEntities.BLACK_BULLHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_bullhead")));
        sink.register(WildlifeEntities.ROCK_BASS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rock_bass")));
        sink.register(WildlifeEntities.STERLET.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("sterlet")));
        sink.register(WildlifeEntities.WESTERN_TUBENOSE_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("western_tubenose_goby")));
        sink.register(WildlifeEntities.CORKWING_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("corkwing_wrasse")));
        sink.register(WildlifeEntities.GOLDSINNY_WRASSE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("goldsinny_wrasse")));
        sink.register(WildlifeEntities.ROCK_COOK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rock_cook")));
        sink.register(WildlifeEntities.POUTING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("pouting")));
        sink.register(WildlifeEntities.SAITHE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("saithe")));
        sink.register(WildlifeEntities.LING.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("ling")));
        sink.register(WildlifeEntities.ROCK_GUNNEL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("rock_gunnel")));
        sink.register(WildlifeEntities.SHANNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("shanny")));
        sink.register(WildlifeEntities.LONG_SPINED_SEA_SCORPION.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("long_spined_sea_scorpion")));
        sink.register(WildlifeEntities.MEDITERRANEAN_PARROTFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("mediterranean_parrotfish")));
        sink.register(WildlifeEntities.BROWN_COMBER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("brown_comber")));
        sink.register(WildlifeEntities.PEACOCK_BLENNY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("peacock_blenny")));
        sink.register(WildlifeEntities.RED_BLACK_TRIPLEFIN.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_black_triplefin")));
        sink.register(WildlifeEntities.BLACK_GOBY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("black_goby")));
        sink.register(WildlifeEntities.LONGSPINE_SNIPEFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("longspine_snipefish")));
        sink.register(WildlifeEntities.DERBIO.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("derbio")));
        sink.register(WildlifeEntities.ATLANTIC_HORSE_MACKEREL.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_horse_mackerel")));
        sink.register(WildlifeEntities.SHI_DRUM.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("shi_drum")));
        sink.register(WildlifeEntities.RED_BANDFISH.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("red_bandfish")));
        sink.register(WildlifeEntities.NURSEHOUND.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("nursehound")));
        sink.register(WildlifeEntities.STARRY_SMOOTH_HOUND.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("starry_smooth_hound")));
        sink.register(WildlifeEntities.TOPE_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("tope_shark")));
        sink.register(WildlifeEntities.BLUNTNOSE_SIXGILL_SHARK.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("bluntnose_sixgill_shark")));
        sink.register(WildlifeEntities.PORBEAGLE.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("porbeagle")));
        sink.register(WildlifeEntities.SMOOTH_HAMMERHEAD.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("smooth_hammerhead")));
        sink.register(WildlifeEntities.UNDULATE_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("undulate_ray")));
        sink.register(WildlifeEntities.SPINY_BUTTERFLY_RAY.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spiny_butterfly_ray")));
        sink.register(WildlifeEntities.SPINY_SPIDER_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spiny_spider_crab")));
        sink.register(WildlifeEntities.VELVET_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("velvet_crab")));
        sink.register(WildlifeEntities.WARTY_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("warty_crab")));
        sink.register(WildlifeEntities.GREAT_RED_HERMIT_CRAB.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("great_red_hermit_crab")));
        sink.register(WildlifeEntities.SPINY_SQUAT_LOBSTER.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spiny_squat_lobster")));
        sink.register(WildlifeEntities.SPOT_TAIL_MANTIS_SHRIMP.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("spot_tail_mantis_shrimp")));
        sink.register(WildlifeEntities.MUSKY_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("musky_octopus")));
        sink.register(WildlifeEntities.ATLANTIC_WHITE_SPOTTED_OCTOPUS.get(), context -> new WildFishRenderer<>(context, WaterWildlife.id("atlantic_white_spotted_octopus")));
    }

    /** Lets the item models of tools/items.py show males, young and other colours by their own icons. Must run once the items exist, on the main thread. */
    public static void registerItemProperties()
    {
        for (WildSpecies species : WildlifeEntities.species())
        {
            for (Item item : List.of(WildlifeItems.fish(species), WildlifeItems.bucket(species)))
            {
                for (ColourVariant variant : species.biology().variants())
                    ItemProperties.register(item, WaterWildlife.id(variant.name()), (stack, level, holder, seed) -> variant.equals(FishStacks.variant(species, stack)) ? 1.0F : 0.0F);
                if (species.biology().hasMaleColours())
                    ItemProperties.register(item, WaterWildlife.id("male"), (stack, level, holder, seed) -> FishStacks.isMale(species, stack) ? 1.0F : 0.0F);
                if (species.biology().hasYoungColours())
                    ItemProperties.register(item, WaterWildlife.id("young"), (stack, level, holder, seed) -> FishStacks.isYoung(species, stack) ? 1.0F : 0.0F);
            }
        }
    }

    public static void registerBlockRenderers(BlockRendererSink sink)
    {
        sink.register(WildlifeBlocks.SMALL_AQUARIUM.get(), CubeRenderer::new);
    }

    public static void registerScreens(ScreenSink sink)
    {
        sink.register(WildlifeBlocks.AQUARIUM_MENU.get(), AquariumScreen::new);
    }

    /** Called about every second while a player looks into the window of an aquarium. */
    public static void showAquarium(AquariumNews news)
    {
        if (Minecraft.getInstance().screen instanceof AquariumScreen screen)
            screen.show(news);
    }

    /** Called when the server sends what this player knows, which waters are around, and at which species to open the book. */
    public static void openGuide(CompoundTag contents)
    {
        Minecraft.getInstance().setScreen(new GuideScreen(Journal.load(contents.getCompound(FieldGuide.PAGES)), LocalWaters.load(contents.getCompound(FieldGuide.WATERS)),
            WildlifeEntities.species().stream().filter(species -> species.id().equals(contents.getString(FieldGuide.SPECIES))).findAny().orElse(null)));
    }

    /** The shape of both loaders' registration of windows. */
    @FunctionalInterface
    public interface ScreenSink
    {
        <M extends AbstractContainerMenu, S extends Screen & MenuAccess<M>> void register(MenuType<? extends M> type, MenuScreens.ScreenConstructor<M, S> screen);
    }

    /** The shape of both loaders' registration of what draws the content of a block. */
    @FunctionalInterface
    public interface BlockRendererSink
    {
        <T extends BlockEntity> void register(BlockEntityType<? extends T> type, BlockEntityRendererProvider<T> renderer);
    }

    /** The shape of both loaders' renderer registration. */
    @FunctionalInterface
    public interface RendererSink
    {
        <T extends Entity> void register(EntityType<? extends T> type, EntityRendererProvider<T> renderer);
    }
}
