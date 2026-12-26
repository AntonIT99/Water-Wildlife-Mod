package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Maldive Anemonefish, Malediven-Anemonenfisch, Poisson-clown des Maldives. */
public class MaldiveAnemonefish extends WildFish
{
    public MaldiveAnemonefish(EntityType<? extends MaldiveAnemonefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MALDIVE_ANEMONEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.maldive_anemonefish.";
    }
}
