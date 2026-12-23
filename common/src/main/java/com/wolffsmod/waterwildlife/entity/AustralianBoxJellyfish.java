package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Australian box jellyfish, Seewespe, guêpe de mer. Nearly invisible, and its sting can kill a person within minutes. */
public class AustralianBoxJellyfish extends WildJellyfish
{
    public AustralianBoxJellyfish(EntityType<? extends AustralianBoxJellyfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AUSTRALIAN_BOX_JELLYFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.australian_box_jellyfish.";
    }
}
