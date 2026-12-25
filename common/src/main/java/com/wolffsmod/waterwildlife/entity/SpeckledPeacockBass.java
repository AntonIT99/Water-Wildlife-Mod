package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Speckled peacock bass, Gefleckter Pfauenbarsch, toucounaré tacheté. The largest cichlid of the Americas. */
public class SpeckledPeacockBass extends WildFish
{
    public SpeckledPeacockBass(EntityType<? extends SpeckledPeacockBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPECKLED_PEACOCK_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.speckled_peacock_bass.";
    }
}
