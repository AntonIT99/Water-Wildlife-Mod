package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Creole perch, Kreolenbarsch, perche créole. The native perch of Patagonia. */
public class CreolePerch extends WildFish
{
    public CreolePerch(EntityType<? extends CreolePerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CREOLE_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.creole_perch.";
    }
}
