package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lion's mane jellyfish, Gelbe Haarqualle, méduse à crinière de lion. The largest of all. */
public class LionsManeJellyfish extends WildJellyfish
{
    public LionsManeJellyfish(EntityType<? extends LionsManeJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LIONS_MANE_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lions_mane_jellyfish.";
    }
}
