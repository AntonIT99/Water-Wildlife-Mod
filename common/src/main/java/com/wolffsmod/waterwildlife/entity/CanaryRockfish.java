package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Canary rockfish, Kanariengelber Felsenfisch, sébaste canari. Orange with a pale band along its side. */
public class CanaryRockfish extends WildFish
{
    public CanaryRockfish(EntityType<? extends CanaryRockfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CANARY_ROCKFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.canary_rockfish.";
    }
}
