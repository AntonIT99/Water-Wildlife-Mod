package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.registries.DeferredRegister;

import net.minecraft.core.registries.Registries;
import net.minecraft.world.flag.FeatureFlags;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.MenuType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.entity.BlockEntityType;

import java.util.function.Supplier;

public final class BlockRegistry
{
    private static final DeferredRegister<Block> BLOCKS = DeferredRegister.create(Registries.BLOCK, WaterWildlife.MOD_ID);
    private static final DeferredRegister<BlockEntityType<?>> ENTITIES = DeferredRegister.create(Registries.BLOCK_ENTITY_TYPE, WaterWildlife.MOD_ID);
    private static final DeferredRegister<MenuType<?>> MENUS = DeferredRegister.create(Registries.MENU, WaterWildlife.MOD_ID);

    private BlockRegistry()
    {}

    public static <T extends Block> Supplier<T> block(String name, Supplier<T> block)
    {
        return BLOCKS.register(name, block);
    }

    /** What some blocks remember. */
    public static <T extends BlockEntity> Supplier<BlockEntityType<T>> entity(String name, Supplier<BlockEntityType<T>> type)
    {
        return ENTITIES.register(name, type)::get;
    }

    /** The window of a block, both on the server and on the client. */
    public static <T extends AbstractContainerMenu> Supplier<MenuType<T>> menu(String name, MenuType.MenuSupplier<T> menu)
    {
        return MENUS.register(name, () -> new MenuType<>(menu, FeatureFlags.VANILLA_SET))::get;
    }

    static void attach(IEventBus modBus)
    {
        BLOCKS.register(modBus);
        ENTITIES.register(modBus);
        MENUS.register(modBus);
    }
}
