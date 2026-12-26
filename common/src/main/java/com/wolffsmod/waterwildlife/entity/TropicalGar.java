package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tropical Gar, Tropischer Knochenhecht, Lépisosté tropical. */
public class TropicalGar extends WildFish
{
    public TropicalGar(EntityType<? extends TropicalGar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TROPICAL_GAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tropical_gar.";
    }
}
