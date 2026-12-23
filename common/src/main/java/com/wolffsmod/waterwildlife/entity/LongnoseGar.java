package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Longnose gar, Gemeiner Knochenhecht, lépisosté osseux. Drifts like a log and snaps sideways at passing fish. */
public class LongnoseGar extends WildFish
{
    public LongnoseGar(EntityType<? extends LongnoseGar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONGNOSE_GAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.longnose_gar.";
    }
}
