package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;
import net.minecraftforge.common.ForgeSpawnEggItem;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.registries.DeferredRegister;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.Component;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.level.Level;

import java.util.List;
import java.util.function.Supplier;

public final class ItemRegistry
{
    private static final DeferredRegister<Item> ITEMS = DeferredRegister.create(Registries.ITEM, WaterWildlife.MOD_ID);

    private ItemRegistry()
    {}

    public static Supplier<Item> spawnEgg(String name, Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
    {
        return ITEMS.register(name, () -> new WildlifeSpawnEgg(type, scientificName, background, spots));
    }

    static void attach(IEventBus modBus)
    {
        ITEMS.register(modBus);
    }

    /** Shows the scientific name, which also makes the creative search find the egg by it. */
    private static final class WildlifeSpawnEgg extends ForgeSpawnEggItem
    {
        private final Component scientificName;

        private WildlifeSpawnEgg(Supplier<? extends EntityType<? extends Mob>> type, String scientificName, int background, int spots)
        {
            super(type, background, spots, new Properties());
            this.scientificName = Component.literal(scientificName).withStyle(ChatFormatting.GRAY, ChatFormatting.ITALIC);
        }

        @Override
        public void appendHoverText(ItemStack stack, @Nullable Level level, List<Component> lines, TooltipFlag flag)
        {
            lines.add(this.scientificName);
            super.appendHoverText(stack, level, lines, flag);
        }
    }
}
