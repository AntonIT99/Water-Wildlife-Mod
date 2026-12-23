package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Abyssal grenadier, Tiefsee-Grenadierfisch, grenadier abyssal. Roams the floor of the deep sea. */
public class AbyssalGrenadier extends WildFish
{
    public AbyssalGrenadier(EntityType<? extends AbyssalGrenadier> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ABYSSAL_GRENADIER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.abyssal_grenadier.";
    }
}
