package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Desert pupfish, Wüstenkärpfling, cyprinodon du désert. Survives in pools hotter than any other fish can bear. */
public class DesertPupfish extends WildFish
{
    public DesertPupfish(EntityType<? extends DesertPupfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DESERT_PUPFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.desert_pupfish.";
    }
}
