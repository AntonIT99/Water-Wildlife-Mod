package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Southern mouthbrooder, Messing-Maulbrüter, incubateur du Sud. Small cichlid of weedy waters from the Congo to the Cape. */
public class SouthernMouthbrooder extends WildFish
{
    public SouthernMouthbrooder(EntityType<? extends SouthernMouthbrooder> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUTHERN_MOUTHBROODER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.southern_mouthbrooder.";
    }
}
