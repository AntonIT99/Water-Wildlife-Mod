package com.wolffsmod.waterwildlife.registry;

import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.aquarium.AquariumMenu;
import com.wolffsmod.waterwildlife.aquarium.CubeBlock;
import com.wolffsmod.waterwildlife.aquarium.CubeEntity;
import com.wolffsmod.waterwildlife.platform.BlockRegistry;

import net.minecraft.world.inventory.MenuType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.SoundType;
import net.minecraft.world.level.block.entity.BlockEntityType;
import net.minecraft.world.level.block.state.BlockBehaviour;
import net.minecraft.world.level.material.MapColor;
import net.minecraft.world.level.material.PushReaction;

import java.util.List;
import java.util.function.Supplier;

public final class WildlifeBlocks
{
    public static final Supplier<AquariumBlock> DARK_AQUARIUM = BlockRegistry.block("dark_aquarium", () -> new AquariumBlock(glass()));
    public static final Supplier<AquariumBlock> WOODEN_AQUARIUM = BlockRegistry.block("wooden_aquarium", () -> new AquariumBlock(glass()));

    public static final Supplier<BlockEntityType<AquariumEntity>> AQUARIUM = BlockRegistry.entity("aquarium",
        () -> BlockEntityType.Builder.of(AquariumEntity::new, DARK_AQUARIUM.get(), WOODEN_AQUARIUM.get()).build(null));

    public static final Supplier<CubeBlock> SMALL_DARK_AQUARIUM = BlockRegistry.block("small_dark_aquarium", () -> new CubeBlock(glass()));
    public static final Supplier<CubeBlock> SMALL_WOODEN_AQUARIUM = BlockRegistry.block("small_wooden_aquarium", () -> new CubeBlock(glass()));

    public static final Supplier<BlockEntityType<CubeEntity>> SMALL_AQUARIUM = BlockRegistry.entity("small_aquarium",
        () -> BlockEntityType.Builder.of(CubeEntity::new, SMALL_DARK_AQUARIUM.get(), SMALL_WOODEN_AQUARIUM.get()).build(null));

    public static final Supplier<MenuType<AquariumMenu>> AQUARIUM_MENU = BlockRegistry.menu("aquarium", AquariumMenu::new);

    private WildlifeBlocks()
    {}

    /** Every block that is drawn as an aquarium. */
    public static List<Block> aquariums()
    {
        return List.of(DARK_AQUARIUM.get(), WOODEN_AQUARIUM.get(), SMALL_DARK_AQUARIUM.get(), SMALL_WOODEN_AQUARIUM.get());
    }

    private static BlockBehaviour.Properties glass()
    {
        // Solid, or water from outside would wash it away: thin walls alone do not count as such.
        return BlockBehaviour.Properties.of().mapColor(MapColor.NONE).strength(0.4F).sound(SoundType.GLASS).noOcclusion().forceSolidOn().pushReaction(PushReaction.BLOCK)
            .lightLevel(state -> state.getValue(AquariumBlock.LIT) ? AquariumBlock.BRIGHTNESS : 0).isValidSpawn((state, level, pos, type) -> false).isRedstoneConductor((state, level, pos) -> false)
            .isSuffocating((state, level, pos) -> false).isViewBlocking((state, level, pos) -> false);
    }

    public static void initialize()
    {}
}
