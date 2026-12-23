package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Powder blue tang, Weißkehl-Doktorfisch, chirurgien à poitrine blanche. */
public class PowderBlueTang extends WildFish
{
    public PowderBlueTang(EntityType<? extends PowderBlueTang> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.POWDER_BLUE_TANG;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.powder_blue_tang.";
    }
}
