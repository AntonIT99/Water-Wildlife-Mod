package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Vampire squid, Vampirtintenfisch, vampire des abysses. Collects what sinks down where hardly any oxygen is left. */
public class VampireSquid extends WildFish
{
    public VampireSquid(EntityType<? extends VampireSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.VAMPIRE_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.vampire_squid.";
    }
}
