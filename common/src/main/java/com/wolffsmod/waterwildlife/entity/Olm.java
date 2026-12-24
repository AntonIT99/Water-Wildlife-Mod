package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Olm, Grottenolm, protée anguillard. Blind and white, it lives in the caves of the Dinaric karst for up to a century. */
public class Olm extends WildFish
{
    public Olm(EntityType<? extends Olm> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OLM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.olm.";
    }
}
