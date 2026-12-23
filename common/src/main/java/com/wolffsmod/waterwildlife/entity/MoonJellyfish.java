package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Moon jellyfish, Ohrenqualle, méduse lune. Drifts in swarms and hardly stings. */
public class MoonJellyfish extends WildJellyfish
{
    public MoonJellyfish(EntityType<? extends MoonJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MOON_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.moon_jellyfish.";
    }
}
