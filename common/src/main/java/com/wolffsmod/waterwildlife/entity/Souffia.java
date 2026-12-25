package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Souffia, Strömer, blageon. A dark band and an orange line along its side. */
public class Souffia extends WildFish
{
    public Souffia(EntityType<? extends Souffia> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUFFIA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.souffia.";
    }
}
