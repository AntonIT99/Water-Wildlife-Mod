package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.neoforge.registries.DeferredRegister;

import net.minecraft.core.registries.Registries;
import net.minecraft.world.item.CreativeModeTab;

import java.util.function.Supplier;

public final class TabRegistry
{
    private static final DeferredRegister<CreativeModeTab> TABS = DeferredRegister.create(Registries.CREATIVE_MODE_TAB, WaterWildlife.MOD_ID);

    private TabRegistry()
    {}

    public static void tab(String name, Supplier<CreativeModeTab> tab)
    {
        TABS.register(name, tab);
    }

    static void attach(IEventBus modBus)
    {
        TABS.register(modBus);
    }
}
